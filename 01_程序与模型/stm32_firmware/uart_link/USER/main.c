/* main.c —— STM32F103C8T6 蓝板 · USART1 串口 + TIM3/TIM4 双路步进脉冲 + 限位保护
 *
 * ============================ 接线 ============================
 * 香橙派 <-> STM32（USART1，115200 8N1，3.3V 电平直连）
 *   香橙派 40pin pin 8  (UTXD0)  ──►  STM32 PA10  (RX)
 *   香橙派 40pin pin 10 (URXD0)  ◄──  STM32 PA9   (TX)
 *   香橙派 40pin pin 6  (GND)    ───  STM32 GND
 *   香橙派 40pin pin 1  (3.3V)   ───  STM32 3V3
 *
 * 驱动器信号（OPTO/COM+ 接 5V，PUL/DIR 由 MCU 拉低触发）：
 *   X: PUL = PA6 (TIM3_CH1)，DIR = PA4
 *   Y: PUL = PB6 (TIM4_CH1)，DIR = PA5
 *   ENA 悬空
 *
 * 限位输入（上拉输入，默认低电平=触发；可用 LIMPOL 命令改极性）：
 *   X 限位 = PB0        Y 限位 = PB1
 *   默认认为是「原点端」的开关（挡住负方向：X 左 / Y 上），可用 LIMDIR 改
 *
 * ============================ 协议（一行一条，\r\n 结尾） ============================
 *   PING              -> PONG
 *   STATUS?           -> STATUS READY / STATUS BUSY
 *   POS?              -> POS 0.000 0.000            （单位 mm）
 *   MOVE X 2.5        -> OK MOVE                    到达 -> DONE
 *   MOVE Y -0.2       -> OK MOVE                    到达 -> DONE
 *                     如果该方向被限位挡住 -> ERR LIMIT（一个脉冲都不发）
 *                     运动中触发限位     -> LIMIT STOP（不发 DONE）
 *   SPEED 0.5         -> OK SPEED 0.500             （mm/s，0.02~5，掉电恢复 2.0）
 *   DIR X 1 / DIR X 0 -> OK DIR                     （只设方向电平，不发脉冲）
 *   DIR Y 1 / DIR Y 0 -> OK DIR
 *   HOME X / HOME Y   -> OK HOME                    碰到限位 -> HOME LIMIT
 *                        退让 0.3mm 并清零该轴位置 -> HOME DONE
 *                        限位没触发（走满 30.5mm）-> HOME FAIL
 *                        被 STOP 打断 -> OK STOP + HOME STOP
 *                        回零依赖限位，LIMENA 0 时直接 ERR LIMITOFF
 *   LIMIT?            -> LIMIT 0 1                  （1=触发，顺序 X Y）
 *   LIMPOL 0|1        -> OK LIMPOL                  （0=低电平触发（默认），1=高电平触发）
 *   LIMDIR 0|1        -> OK LIMDIR                  （0=限位在原点端挡负方向（默认），1=在远端挡正方向）
 *   STOP              -> OK STOP
 *   其他              -> ERR UNKNOWN
 *
 * 脉冲参数：3200 脉冲/mm；72MHz/(PSC=7+1)=9MHz 计数时钟；
 *           默认 2 mm/s -> 6.4kHz -> ARR=1405；可用 SPEED 降到 0.2~0.5 排堵转/共振
 */
#include "stm32f10x.h"
#include "stm32f10x_usart.h"
#include "stm32f10x_tim.h"
#include <string.h>

#define LINE_MAX        80
#define LED_GPIO        GPIOC
#define LED_PIN         GPIO_Pin_13

#define PULSES_PER_MM   3200.0f
#define TIM_PRESCALER   7u               /* 72MHz/(7+1) = 9MHz */
#define TIM_CK_HZ       9000000u

/* ---- 轴引脚 ---- */
#define X_PUL_PORT      GPIOA
#define X_PUL_PIN       GPIO_Pin_6       /* TIM3_CH1 */
#define X_DIR_PORT      GPIOA
#define X_DIR_PIN       GPIO_Pin_4
#define Y_PUL_PORT      GPIOB
#define Y_PUL_PIN       GPIO_Pin_6       /* TIM4_CH1 */
#define Y_DIR_PORT      GPIOA
#define Y_DIR_PIN       GPIO_Pin_5
/* Y 方向同时输出到另外两个空闲脚，方便换线绕过疑似损坏的引脚 */
#define Y_DIR_ALT1_PIN  GPIO_Pin_5       /* PB5 */
#define Y_DIR_ALT2_PIN  GPIO_Pin_7       /* PB7 */

/* ---- 限位引脚 ---- */
#define LIM_PORT        GPIOB
#define X_LIM_PIN       GPIO_Pin_0
#define Y_LIM_PIN       GPIO_Pin_1

static char             g_line[LINE_MAX];
static volatile uint8_t g_line_len   = 0;
static volatile uint8_t g_line_ready = 0;

static volatile uint8_t  g_moving = 0;
static volatile uint32_t g_target = 0;
static volatile uint32_t g_count  = 0;
static volatile uint8_t  g_done   = 0;
static volatile uint8_t  g_axis   = 'X';
static volatile uint8_t  g_limit_hit = 0;      /* 运动中撞限位标志，主循环负责回 LIMIT STOP */

static int32_t g_pos_x_pul = 0;
static int32_t g_pos_y_pul = 0;

static volatile float    g_speed_mm_s = 2.0f;
static volatile uint16_t g_arr        = 1405;

/* 限位配置：1 = 低电平触发（上拉，光电开关遮光拉低）；0 = 高电平触发 */
static volatile uint8_t  g_lim_active_low = 1;
/* 限位位置：0 = 原点端开关（挡住负方向：X 左 / Y 上）；1 = 远端开关（挡住正方向） */
static volatile uint8_t  g_lim_far_side   = 0;
/* 限位总开关：1 = 启用（默认），0 = 忽略（线没接好或干扰大时可临时关掉） */
static volatile uint8_t  g_lim_enable = 1;
/* 去抖：每 32 个脉冲采样一次，连续 3 次为真才算，抗电机线干扰 */
#define LIM_SAMPLE_MASK 31u
#define LIM_CONFIRM     3u
static volatile uint8_t  g_lim_hits_x = 0;
static volatile uint8_t  g_lim_hits_y = 0;

/* JOG 往返自测：剩余步数 / 当前步序号 / 每步位移 / 轴 */
static volatile uint8_t  g_jog_times = 0;
static volatile uint8_t  g_jog_phase = 0;
static volatile float    g_jog_mm    = 2.0f;
static volatile uint8_t  g_jog_axis  = 'Y';

/* HOME 回零（靠限位建原点）
 *   phase 0 = 空闲，1 = 朝限位端找原点，2 = 已压到限位待退让，3 = 退让中
 * 回零期间的移动用 quiet 模式：不回报 DONE，避免上位机把定位当成 MOVE 到位。
 */
static volatile uint8_t  g_homing     = 0;
static volatile uint8_t  g_home_phase = 0;
static volatile uint8_t  g_home_axis  = 'X';
static volatile uint8_t  g_home_abort = 0;
static volatile uint8_t  g_quiet_done = 0;

#define HOME_TRAVEL_MM  30.5f    /* 略大于 30mm 行程，保证能压到限位 */
#define HOME_BACKOFF_MM 0.30f    /* 压到限位后退让，确保开关脱开 */

static void LED_Init(void);
static void DIR_Init(void);
static void Limit_Init(void);
static void USART1_Init(void);
static void TIM3_Init(void);
static void TIM4_Init(void);
static void SendStr(const char *s);
static void SendUInt(uint32_t v);
static void SendMm(int32_t pulses);
static void StartMove(uint8_t axis, float mm);
static void StartRaw(uint8_t axis, uint8_t level, float mm);
static void StartHome(uint8_t axis);
static void StopMove(void);
static void HandleLine(char *s);
static void Delay_ms(uint32_t ms);
static float ParseFloat(const char *p);
static void SetSpeed(float mm_s);
static void ApplyDir(uint8_t axis, uint8_t level);
static uint8_t LimitActive(uint8_t axis);
static uint8_t LimitBlocked(uint8_t axis, float mm);

/*******************************************************************************
* USART1 中断：收字节、拼成一行
*******************************************************************************/
void USART1_IRQHandler(void)
{
  if (USART_GetITStatus(USART1, USART_IT_RXNE) != RESET)
  {
    char c = (char)(USART_ReceiveData(USART1) & 0xFF);

    if (c == '\n' || c == '\r')
    {
      if ((g_line_len > 0) && (g_line_ready == 0))
      {
        g_line[g_line_len] = '\0';
        g_line_ready = 1;
      }
    }
    else if (g_line_ready == 0)
    {
      if (g_line_len < (LINE_MAX - 1))
      {
        g_line[g_line_len++] = c;
      }
      else
      {
        g_line_len = 0;
      }
    }

    USART_ClearITPendingBit(USART1, USART_IT_RXNE);
  }
}

/*******************************************************************************
* 限位读取（ISR 里也用，必须短）
*******************************************************************************/
static uint8_t LimitActive(uint8_t axis)
{
  uint8_t  level;
  uint16_t pin = (axis == 'X') ? X_LIM_PIN : Y_LIM_PIN;

  level = GPIO_ReadInputDataBit(LIM_PORT, pin) ? 1u : 0u;
  return g_lim_active_low ? (uint8_t)(level == 0u) : (uint8_t)(level == 1u);
}

/* 这个方向是否被已触发的限位挡住 */
static uint8_t LimitBlocked(uint8_t axis, float mm)
{
  if (!g_lim_enable) return 0;
  if (!LimitActive(axis)) return 0;
  if (g_lim_far_side) return (uint8_t)(mm > 0.0f);
  return (uint8_t)(mm < 0.0f);
}

/* 运动中采样限位：每 32 脉冲一次，连续 LIM_CONFIRM 次为真才认（抗干扰） */
static uint8_t LimitTick(uint8_t axis)
{
  if (!g_lim_enable) return 0;
  if ((g_count & LIM_SAMPLE_MASK) != 0u) return 0;

  if (LimitActive(axis))
  {
    if (axis == 'X')
    {
      if (g_lim_hits_x < 255u) g_lim_hits_x++;
      return (uint8_t)(g_lim_hits_x >= LIM_CONFIRM);
    }
    if (g_lim_hits_y < 255u) g_lim_hits_y++;
    return (uint8_t)(g_lim_hits_y >= LIM_CONFIRM);
  }

  if (axis == 'X') g_lim_hits_x = 0;
  else             g_lim_hits_y = 0;
  return 0;
}

/*******************************************************************************
* TIM3 更新中断（X 轴）：每个更新事件 = 1 个步进脉冲
*******************************************************************************/
void TIM3_IRQHandler(void)
{
  if (TIM_GetITStatus(TIM3, TIM_IT_Update) != RESET)
  {
    TIM_ClearITPendingBit(TIM3, TIM_IT_Update);

    if (g_moving && g_axis == 'X')
    {
      g_count++;
      if (g_count >= g_target)
      {
        g_moving = 0;
        if (!g_quiet_done) g_done = 1;   /* 回零期间的定位不回报 DONE */
        TIM_Cmd(TIM3, DISABLE);
        TIM_SetCompare1(TIM3, 0);
      }
      else if (LimitTick('X'))            /* 一撞限位立刻停，不等走完 */
      {
        g_moving    = 0;
        g_done      = 0;
        g_limit_hit = 1;
        TIM_Cmd(TIM3, DISABLE);
        TIM_SetCompare1(TIM3, 0);
      }
    }
  }
}

/*******************************************************************************
* TIM4 更新中断（Y 轴）
*******************************************************************************/
void TIM4_IRQHandler(void)
{
  if (TIM_GetITStatus(TIM4, TIM_IT_Update) != RESET)
  {
    TIM_ClearITPendingBit(TIM4, TIM_IT_Update);

    if (g_moving && g_axis == 'Y')
    {
      g_count++;
      if (g_count >= g_target)
      {
        g_moving = 0;
        if (!g_quiet_done) g_done = 1;   /* 回零期间的定位不回报 DONE */
        TIM_Cmd(TIM4, DISABLE);
        TIM_SetCompare1(TIM4, 0);
      }
      else if (LimitTick('Y'))
      {
        g_moving    = 0;
        g_done      = 0;
        g_limit_hit = 1;
        TIM_Cmd(TIM4, DISABLE);
        TIM_SetCompare1(TIM4, 0);
      }
    }
  }
}

/*******************************************************************************
* LED：蓝板 PC13，低电平点亮
*******************************************************************************/
static void LED_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStructure;

  RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOC, ENABLE);

  GPIO_InitStructure.GPIO_Pin   = LED_PIN;
  GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_Out_PP;
  GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
  GPIO_Init(LED_GPIO, &GPIO_InitStructure);

  GPIO_ResetBits(LED_GPIO, LED_PIN);
}

/*******************************************************************************
* DIR：X = PA4；Y = PA5 + PB5 + PB7（三个脚同时输出同相电平）
*   Y 输出到多个脚，是为了绕开"某个脚疑似损坏"：直接把 Y 的 DIR 线插到
*   其中任意一个脚（PB5 / PB7）都能用，不用重新烧录。
*******************************************************************************/
static void DIR_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStructure;

  RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_GPIOB, ENABLE);

  GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_Out_PP;
  GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;

  GPIO_InitStructure.GPIO_Pin = X_DIR_PIN;
  GPIO_Init(X_DIR_PORT, &GPIO_InitStructure);

  GPIO_InitStructure.GPIO_Pin = Y_DIR_PIN;
  GPIO_Init(Y_DIR_PORT, &GPIO_InitStructure);

  GPIO_InitStructure.GPIO_Pin = Y_DIR_ALT1_PIN | Y_DIR_ALT2_PIN;
  GPIO_Init(GPIOB, &GPIO_InitStructure);

  GPIO_ResetBits(X_DIR_PORT, X_DIR_PIN);
  GPIO_ResetBits(Y_DIR_PORT, Y_DIR_PIN);
  GPIO_ResetBits(GPIOB, Y_DIR_ALT1_PIN | Y_DIR_ALT2_PIN);
}

/*******************************************************************************
* 限位输入：PB0 = X，PB1 = Y，上拉输入（未接开关时读到高电平=未触发）
*******************************************************************************/
static void Limit_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStructure;

  RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOB, ENABLE);

  GPIO_InitStructure.GPIO_Pin  = X_LIM_PIN | Y_LIM_PIN;
  GPIO_InitStructure.GPIO_Mode = GPIO_Mode_IPU;
  GPIO_Init(LIM_PORT, &GPIO_InitStructure);
}

/*******************************************************************************
* 只设方向、不发脉冲
*******************************************************************************/
static void ApplyDir(uint8_t axis, uint8_t level)
{
  if (axis == 'X')
  {
    if (level) GPIO_SetBits(X_DIR_PORT, X_DIR_PIN);
    else       GPIO_ResetBits(X_DIR_PORT, X_DIR_PIN);
  }
  else
  {
    if (level)
    {
      GPIO_SetBits(Y_DIR_PORT, Y_DIR_PIN);
      GPIO_SetBits(GPIOB, Y_DIR_ALT1_PIN | Y_DIR_ALT2_PIN);
    }
    else
    {
      GPIO_ResetBits(Y_DIR_PORT, Y_DIR_PIN);
      GPIO_ResetBits(GPIOB, Y_DIR_ALT1_PIN | Y_DIR_ALT2_PIN);
    }
  }
}

/*******************************************************************************
* USART1：PA9=TX / PA10=RX，115200 8N1
*******************************************************************************/
static void USART1_Init(void)
{
  GPIO_InitTypeDef  GPIO_InitStructure;
  USART_InitTypeDef USART_InitStructure;
  NVIC_InitTypeDef  NVIC_InitStructure;

  RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_USART1 | RCC_APB2Periph_AFIO, ENABLE);

  GPIO_InitStructure.GPIO_Pin   = GPIO_Pin_9;
  GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
  GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_AF_PP;
  GPIO_Init(GPIOA, &GPIO_InitStructure);

  GPIO_InitStructure.GPIO_Pin  = GPIO_Pin_10;
  GPIO_InitStructure.GPIO_Mode = GPIO_Mode_IN_FLOATING;
  GPIO_Init(GPIOA, &GPIO_InitStructure);

  USART_InitStructure.USART_BaudRate            = 115200;
  USART_InitStructure.USART_WordLength          = USART_WordLength_8b;
  USART_InitStructure.USART_StopBits            = USART_StopBits_1;
  USART_InitStructure.USART_Parity              = USART_Parity_No;
  USART_InitStructure.USART_HardwareFlowControl = USART_HardwareFlowControl_None;
  USART_InitStructure.USART_Mode                = USART_Mode_Rx | USART_Mode_Tx;
  USART_Init(USART1, &USART_InitStructure);

  USART_ITConfig(USART1, USART_IT_RXNE, ENABLE);

  NVIC_InitStructure.NVIC_IRQChannel                   = USART1_IRQn;
  NVIC_InitStructure.NVIC_IRQChannelPreemptionPriority = 2;
  NVIC_InitStructure.NVIC_IRQChannelSubPriority        = 0;
  NVIC_InitStructure.NVIC_IRQChannelCmd                = ENABLE;
  NVIC_Init(&NVIC_InitStructure);

  USART_Cmd(USART1, ENABLE);
}

/*******************************************************************************
* TIM3 脉冲发生（X 轴）：PA6=CH1
*******************************************************************************/
static void TIM3_Init(void)
{
  GPIO_InitTypeDef        GPIO_InitStructure;
  TIM_TimeBaseInitTypeDef TIM_TimeBaseStructure;
  TIM_OCInitTypeDef       TIM_OCInitStructure;
  NVIC_InitTypeDef        NVIC_InitStructure;

  RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_AFIO, ENABLE);
  RCC_APB1PeriphClockCmd(RCC_APB1Periph_TIM3, ENABLE);

  GPIO_InitStructure.GPIO_Pin   = X_PUL_PIN;
  GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_AF_PP;
  GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
  GPIO_Init(X_PUL_PORT, &GPIO_InitStructure);

  TIM_TimeBaseStructure.TIM_Prescaler         = TIM_PRESCALER;
  TIM_TimeBaseStructure.TIM_Period            = g_arr;
  TIM_TimeBaseStructure.TIM_ClockDivision     = TIM_CKD_DIV1;
  TIM_TimeBaseStructure.TIM_CounterMode       = TIM_CounterMode_Up;
  TIM_TimeBaseStructure.TIM_RepetitionCounter = 0;
  TIM_TimeBaseInit(TIM3, &TIM_TimeBaseStructure);

  TIM_OCInitStructure.TIM_OCMode      = TIM_OCMode_PWM1;
  TIM_OCInitStructure.TIM_OutputState = TIM_OutputState_Enable;
  TIM_OCInitStructure.TIM_Pulse       = 0;
  TIM_OCInitStructure.TIM_OCPolarity  = TIM_OCPolarity_High;
  TIM_OC1Init(TIM3, &TIM_OCInitStructure);
  TIM_OC1PreloadConfig(TIM3, TIM_OCPreload_Enable);

  TIM_ARRPreloadConfig(TIM3, ENABLE);
  TIM_ITConfig(TIM3, TIM_IT_Update, ENABLE);

  NVIC_InitStructure.NVIC_IRQChannel                   = TIM3_IRQn;
  NVIC_InitStructure.NVIC_IRQChannelPreemptionPriority = 1;
  NVIC_InitStructure.NVIC_IRQChannelSubPriority        = 0;
  NVIC_InitStructure.NVIC_IRQChannelCmd                = ENABLE;
  NVIC_Init(&NVIC_InitStructure);

  TIM_Cmd(TIM3, DISABLE);
}

/*******************************************************************************
* TIM4 脉冲发生（Y 轴）：PB6=CH1
*******************************************************************************/
static void TIM4_Init(void)
{
  GPIO_InitTypeDef        GPIO_InitStructure;
  TIM_TimeBaseInitTypeDef TIM_TimeBaseStructure;
  TIM_OCInitTypeDef       TIM_OCInitStructure;
  NVIC_InitTypeDef        NVIC_InitStructure;

  RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOB | RCC_APB2Periph_AFIO, ENABLE);
  RCC_APB1PeriphClockCmd(RCC_APB1Periph_TIM4, ENABLE);

  GPIO_InitStructure.GPIO_Pin   = Y_PUL_PIN;
  GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_AF_PP;
  GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
  GPIO_Init(Y_PUL_PORT, &GPIO_InitStructure);

  TIM_TimeBaseStructure.TIM_Prescaler         = TIM_PRESCALER;
  TIM_TimeBaseStructure.TIM_Period            = g_arr;
  TIM_TimeBaseStructure.TIM_ClockDivision     = TIM_CKD_DIV1;
  TIM_TimeBaseStructure.TIM_CounterMode       = TIM_CounterMode_Up;
  TIM_TimeBaseStructure.TIM_RepetitionCounter = 0;
  TIM_TimeBaseInit(TIM4, &TIM_TimeBaseStructure);

  TIM_OCInitStructure.TIM_OCMode      = TIM_OCMode_PWM1;
  TIM_OCInitStructure.TIM_OutputState = TIM_OutputState_Enable;
  TIM_OCInitStructure.TIM_Pulse       = 0;
  TIM_OCInitStructure.TIM_OCPolarity  = TIM_OCPolarity_High;
  TIM_OC1Init(TIM4, &TIM_OCInitStructure);
  TIM_OC1PreloadConfig(TIM4, TIM_OCPreload_Enable);

  TIM_ARRPreloadConfig(TIM4, ENABLE);
  TIM_ITConfig(TIM4, TIM_IT_Update, ENABLE);

  NVIC_InitStructure.NVIC_IRQChannel                   = TIM4_IRQn;
  NVIC_InitStructure.NVIC_IRQChannelPreemptionPriority = 1;
  NVIC_InitStructure.NVIC_IRQChannelSubPriority        = 0;
  NVIC_InitStructure.NVIC_IRQChannelCmd                = ENABLE;
  NVIC_Init(&NVIC_InitStructure);

  TIM_Cmd(TIM4, DISABLE);
}

/*******************************************************************************
* 串口发送
*******************************************************************************/
static void SendStr(const char *s)
{
  while (*s)
  {
    while (USART_GetFlagStatus(USART1, USART_FLAG_TXE) == RESET)
    {
    }
    USART_SendData(USART1, (uint16_t)(*s++));
  }
}

static void SendUInt(uint32_t v)
{
  char buf[12];
  int  i = 0;

  if (v == 0)
  {
    while (USART_GetFlagStatus(USART1, USART_FLAG_TXE) == RESET) {}
    USART_SendData(USART1, (uint16_t)'0');
    return;
  }
  while (v > 0 && i < 11)
  {
    buf[i++] = (char)('0' + (v % 10));
    v /= 10;
  }
  while (i-- > 0)
  {
    char c = buf[i];
    while (USART_GetFlagStatus(USART1, USART_FLAG_TXE) == RESET) {}
    USART_SendData(USART1, (uint16_t)c);
  }
}

/* 脉冲数 -> mm，三位小数 */
static void SendMm(int32_t pulses)
{
  int32_t v = (int32_t)(((int64_t)pulses * 1000) / 3200);
  char buf[4];
  uint32_t f;

  if (v < 0)
  {
    SendStr("-");
    v = -v;
  }

  SendUInt((uint32_t)(v / 1000));
  SendStr(".");

  f = (uint32_t)(v % 1000);
  buf[0] = (char)('0' + (f / 100));
  buf[1] = (char)('0' + ((f / 10) % 10));
  buf[2] = (char)('0' + (f % 10));
  buf[3] = '\0';
  SendStr(buf);
}

/*******************************************************************************
* 设置脉冲频率：mm/s -> ARR（9MHz 计数时钟）
*******************************************************************************/
static void SetSpeed(float mm_s)
{
  uint32_t f, arr;

  if (mm_s < 0.02f) mm_s = 0.02f;
  if (mm_s > 5.0f)  mm_s = 5.0f;
  g_speed_mm_s = mm_s;

  f = (uint32_t)(mm_s * PULSES_PER_MM + 0.5f);
  if (f < 1) f = 1;

  arr = TIM_CK_HZ / f;
  if (arr < 2)     arr = 2;
  if (arr > 65536) arr = 65536;
  g_arr = (uint16_t)(arr - 1);

  TIM_SetAutoreload(TIM3, g_arr);
  TIM_SetAutoreload(TIM4, g_arr);

  SendStr("OK SPEED ");
  SendUInt((uint32_t)(mm_s * 1000.0f));
  SendStr("\r\n");
}

/*******************************************************************************
* 启动一次移动
*******************************************************************************/
static void StartMove(uint8_t axis, float mm)
{
  uint32_t n;
  int32_t  dn;
  uint16_t ccr;

  if (g_moving || g_homing)   /* 回零途中（含待退让）不接受普通 MOVE */
  {
    SendStr("ERR BUSY\r\n");
    return;
  }

  n = (uint32_t)((mm < 0 ? -mm : mm) * PULSES_PER_MM + 0.5f);

  if (n == 0)
  {
    SendStr("OK MOVE\r\n");
    SendStr("DONE\r\n");
    return;
  }

  /* 出发前先看限位：往触发的那一侧走，一个脉冲都不发 */
  if (LimitBlocked(axis, mm))
  {
    SendStr("ERR LIMIT\r\n");
    return;
  }

  ApplyDir(axis, (mm >= 0) ? 1 : 0);

  ccr = (uint16_t)(((uint32_t)g_arr + 1u) / 2u);

  g_axis    = axis;
  g_count   = 0;
  g_target  = n;
  g_moving  = 1;
  g_done    = 0;
  g_limit_hit = 0;
  g_quiet_done = 0;      /* 普通 MOVE 必须回报 DONE（回零可能刚用过 quiet） */
  g_lim_hits_x = 0;
  g_lim_hits_y = 0;

  if (axis == 'X')
  {
    TIM_SetCompare1(TIM3, ccr);
    TIM_Cmd(TIM3, ENABLE);
  }
  else
  {
    TIM_SetCompare1(TIM4, ccr);
    TIM_Cmd(TIM4, ENABLE);
  }

  dn = (int32_t)n;
  if (mm < 0) dn = -dn;
  if (axis == 'X') g_pos_x_pul += dn;
  else             g_pos_y_pul += dn;

  SendStr("OK MOVE\r\n");
}

/*******************************************************************************
* 不检查限位的“直接起步”：只给方向电平 + 装脉冲数
*   level: 1 = 正方向，0 = 负方向
*   不更新 g_pos（回零专用：到位后位置由 HOME 流程重新定义）
*   不动 g_speed，沿用当前 SPEED
*******************************************************************************/
static void StartRaw(uint8_t axis, uint8_t level, float mm)
{
  uint32_t n;
  uint16_t ccr;

  if (g_moving) { return; }   /* 调用者（StartHome）已检查，这里只做防御，不回包 */

  n = (uint32_t)(((mm < 0.0f) ? -mm : mm) * PULSES_PER_MM + 0.5f);
  if (n == 0u) { return; }

  ApplyDir(axis, level);
  ccr = (uint16_t)(((uint32_t)g_arr + 1u) / 2u);

  g_axis      = axis;
  g_count     = 0;
  g_target    = n;
  g_moving    = 1;
  g_done      = 0;
  g_limit_hit = 0;
  g_lim_hits_x = 0;
  g_lim_hits_y = 0;
  g_quiet_done = 1;               /* 回零期间的移动不回报 DONE */

  if (axis == 'X')
  {
    TIM_SetCompare1(TIM3, ccr);
    TIM_Cmd(TIM3, ENABLE);
  }
  else
  {
    TIM_SetCompare1(TIM4, ccr);
    TIM_Cmd(TIM4, ENABLE);
  }
}

/*******************************************************************************
* HOME：回零（用限位开关建原点）
*   朝“限位所在的那一端”走满 HOME_TRAVEL_MM：
*     - 途中压到限位 -> HOME LIMIT，主循环接着退让 HOME_BACKOFF_MM 并清零位置
*     - 走完都没压到   -> HOME FAIL（限位没接 / 极性反了，不会盲猜原点）
*   注意：限位必须可用（LIMENA 1），否则拒绝回零。
*******************************************************************************/
static void StartHome(uint8_t axis)
{
  if (g_moving || g_homing || (g_jog_times > 0u))
  {
    SendStr("ERR BUSY\r\n");
    return;
  }
  if (!g_lim_enable)
  {
    SendStr("ERR LIMITOFF\r\n");   /* 回零依赖限位，不能关 */
    return;
  }

  g_home_axis  = axis;
  g_home_abort = 0;
  g_lim_hits_x = 0;
  g_lim_hits_y = 0;

  if (LimitActive(axis))
  {
    /* 已经压在开关上：直接进退让阶段 */
    g_homing     = 1;
    g_home_phase = 2;
    SendStr("OK HOME\r\n");
    return;
  }

  g_homing     = 1;
  g_home_phase = 1;
  /* 限位在原点端（默认）就朝负方向找，在远端就朝正方向找 */
  StartRaw(axis, g_lim_far_side ? 1u : 0u, HOME_TRAVEL_MM);
  SendStr("OK HOME\r\n");
}

/*******************************************************************************
* 停止脉冲（STOP 命令）
*******************************************************************************/
static void StopMove(void)
{
  if (g_homing)
  {
    /* 回零中被打断：停止脉冲，并告诉上位机这次回零作废 */
    g_homing     = 0;
    g_home_phase = 0;
    g_home_abort = 1;
    g_quiet_done = 0;
  }
  if (g_moving)
  {
    g_moving = 0;
    g_done   = 0;
    g_quiet_done = 0;
    TIM_Cmd(TIM3, DISABLE);
    TIM_Cmd(TIM4, DISABLE);
    TIM_SetCompare1(TIM3, 0);
    TIM_SetCompare1(TIM4, 0);
  }
  SendStr("OK STOP\r\n");
}

/*******************************************************************************
* 粗略毫秒延时
*******************************************************************************/
static void Delay_ms(uint32_t ms)
{
  volatile uint32_t i;
  while (ms--)
  {
    for (i = 0; i < 7200; i++)
    {
      __NOP();
    }
  }
}

/*******************************************************************************
* 极简 float 解析
*******************************************************************************/
static float ParseFloat(const char *p)
{
  float v = 0.0f, frac = 0.0f, div = 1.0f;
  uint8_t neg = 0;

  if (*p == '-') { neg = 1; p++; }
  else if (*p == '+') { p++; }

  while (*p >= '0' && *p <= '9') { v = v * 10.0f + (float)(*p - '0'); p++; }

  if (*p == '.')
  {
    p++;
    while (*p >= '0' && *p <= '9') { div *= 10.0f; frac = frac * 10.0f + (float)(*p - '0'); p++; }
    v += frac / div;
  }

  return neg ? -v : v;
}

/*******************************************************************************
* 行协议
*******************************************************************************/
static void HandleLine(char *s)
{
  char *e;

  while (*s == ' ' || *s == '\t') s++;
  e = s + strlen(s);
  while (e > s && (e[-1] == ' ' || e[-1] == '\t')) *--e = '\0';
  if (*s == '\0') return;

  if (strcmp(s, "PING") == 0)    { SendStr("PONG\r\n");            return; }
  if (strcmp(s, "STATUS?") == 0) { SendStr((g_moving || g_homing) ? "STATUS BUSY\r\n" : "STATUS READY\r\n"); return; }
  if (strcmp(s, "POS?") == 0)
  {
    SendStr("POS ");
    SendMm(g_pos_x_pul);
    SendStr(" ");
    SendMm(g_pos_y_pul);
    SendStr("\r\n");
    return;
  }
  if (strcmp(s, "STOP") == 0)    { StopMove();                     return; }

  /* HOME X / HOME Y：靠限位回零（先压限位，再退让 0.3mm，最后位置清零） */
  if (strncmp(s, "HOME", 4) == 0)
  {
    const char *p = s + 4;
    char axis;

    while (*p == ' ') p++;
    axis = *p;
    if (axis == 'X' || axis == 'x' || axis == 'Y' || axis == 'y')
    {
      StartHome((axis == 'X' || axis == 'x') ? 'X' : 'Y');
    }
    else
    {
      SendStr("ERR AXIS\r\n");   /* 必须指定轴：HOME X / HOME Y */
    }
    return;
  }

  /* LIMIT?：读两路限位，1=触发 */
  if (strcmp(s, "LIMIT?") == 0)
  {
    SendStr("LIMIT ");
    SendUInt(LimitActive('X') ? 1u : 0u);
    SendStr(" ");
    SendUInt(LimitActive('Y') ? 1u : 0u);
    SendStr("\r\n");
    return;
  }

  /* LIMPOL 0|1：0=低电平触发（默认），1=高电平触发 */
  if (strncmp(s, "LIMPOL", 6) == 0)
  {
    const char *p = s + 6;
    while (*p == ' ') p++;
    if (*p == '\0') { SendStr("ERR ARG\r\n"); return; }
    g_lim_active_low = (ParseFloat(p) > 0.5f) ? 0u : 1u;
    SendStr("OK LIMPOL\r\n");
    return;
  }

  /* JOG <axis> <mm> <times>：往返自测，正反交替走，用来判断方向有没有生效 */
  if (strncmp(s, "JOG", 3) == 0)
  {
    const char *p = s + 3;
    char axis;
    float mm;
    int  times;

    while (*p == ' ') p++;
    axis = *p;
    if (axis == 'x') axis = 'X';
    if (axis == 'y') axis = 'Y';
    if (axis != 'X' && axis != 'Y') { SendStr("ERR AXIS\r\n"); return; }

    p++;
    while (*p == ' ') p++;
    if (*p == '\0') { SendStr("ERR ARG\r\n"); return; }
    mm = ParseFloat(p);
    if (mm < 0.0f) mm = -mm;

    while ((*p != '\0') && (*p != ' ')) p++;
    while (*p == ' ') p++;
    times = (int)ParseFloat(p);

    if (mm < 0.05f) mm = 0.05f;
    if (mm > 10.0f) mm = 10.0f;
    if (times < 1)   times = 1;
    if (times > 30)  times = 30;

    if (g_moving || g_homing || (g_jog_times > 0u)) { SendStr("ERR BUSY\r\n"); return; }

    g_jog_mm    = mm;
    g_jog_axis  = axis;
    g_jog_phase = 0;
    g_jog_times = (uint8_t)times;
    SendStr("OK JOG\r\n");
    return;
  }

  /* LIMENA 0|1：限位总开关（0=临时忽略限位，1=启用） */
  if (strncmp(s, "LIMENA", 6) == 0)
  {
    const char *p = s + 6;
    while (*p == ' ') p++;
    if (*p == '\0') { SendStr("ERR ARG\r\n"); return; }
    g_lim_enable = (ParseFloat(p) > 0.5f) ? 1u : 0u;
    SendStr("OK LIMENA\r\n");
    return;
  }

  /* LIMDIR 0|1：0=限位在原点端挡负方向（默认），1=在远端挡正方向 */
  if (strncmp(s, "LIMDIR", 6) == 0)
  {
    const char *p = s + 6;
    while (*p == ' ') p++;
    if (*p == '\0') { SendStr("ERR ARG\r\n"); return; }
    g_lim_far_side = (ParseFloat(p) > 0.5f) ? 1u : 0u;
    SendStr("OK LIMDIR\r\n");
    return;
  }

  /* SPEED <mm/s> */
  if (strncmp(s, "SPEED", 5) == 0)
  {
    const char *p = s + 5;
    while (*p == ' ') p++;
    if (*p == '\0') { SendStr("ERR ARG\r\n"); return; }
    SetSpeed(ParseFloat(p));
    return;
  }

  /* DIR X 1 / DIR Y 0 */
  if (strncmp(s, "DIR", 3) == 0)
  {
    const char *p = s + 3;
    char axis;

    while (*p == ' ') p++;
    axis = *p;
    if (axis == 'x') axis = 'X';
    if (axis == 'y') axis = 'Y';

    if (axis != 'X' && axis != 'Y') { SendStr("ERR AXIS\r\n"); return; }
    p++;
    while (*p == ' ') p++;
    if (*p == '\0') { SendStr("ERR ARG\r\n"); return; }

    ApplyDir((uint8_t)axis, (ParseFloat(p) > 0.5f) ? 1u : 0u);
    SendStr("OK DIR\r\n");
    return;
  }

  if (strncmp(s, "MOVE", 4) == 0)
  {
    const char *p = s + 4;
    char axis;

    while (*p == ' ') p++;
    axis = *p;

    if (axis == 'X' || axis == 'x' || axis == 'Y' || axis == 'y')
    {
      float mm;
      p++;
      while (*p == ' ') p++;
      mm = ParseFloat(p);
      StartMove((axis == 'X' || axis == 'x') ? 'X' : 'Y', mm);
    }
    else
    {
      SendStr("ERR AXIS\r\n");
    }
    return;
  }

  SendStr("ERR UNKNOWN\r\n");
}

/*******************************************************************************
* main
*******************************************************************************/
int main(void)
{
  uint8_t  i;

  /* 默认速度 2 mm/s，先算好 ARR 再初始化定时器 */
  g_speed_mm_s = 2.0f;
  {
    uint32_t f   = (uint32_t)(g_speed_mm_s * PULSES_PER_MM + 0.5f);
    uint32_t arr = TIM_CK_HZ / f;
    if (arr < 2)     arr = 2;
    if (arr > 65536) arr = 65536;
    g_arr = (uint16_t)(arr - 1);
  }

  LED_Init();
  DIR_Init();
  Limit_Init();
  USART1_Init();
  TIM3_Init();
  TIM4_Init();

  for (i = 0; i < 5; i++)
  {
    SendStr("\r\n==== STEP LINK (PUL X=PA6/Y=PB6, DIR X=PA4, Y=PA5+PB5+PB7, LIM X=PB0/Y=PB1) ====\r\n");
    SendStr("CMDS: PING | POS? | MOVE X 2.5 | JOG Y 2 3 | HOME X | SPEED 0.5 | LIMIT? | LIMENA 0|1 | STOP\r\n");
    Delay_ms(60);
  }

  while (1)
  {
    if (g_line_ready)
    {
      char    buf[LINE_MAX];
      uint8_t n = g_line_len;

      memcpy(buf, g_line, n);
      buf[n] = '\0';

      g_line_len   = 0;
      g_line_ready = 0;

      HandleLine(buf);
    }

    /* 运动中撞限位：主循环统一回报（先于 DONE，避免误当到位） */
    if (g_limit_hit)
    {
      g_limit_hit = 0;
      if (g_homing && (g_home_phase == 1u))
      {
        /* 回零压到限位：进入退让阶段（下一段处理） */
        g_home_phase = 2u;
        SendStr("HOME LIMIT\r\n");
      }
      else if (g_homing && (g_home_phase == 3u))
      {
        /* 退让方向又碰到限位：LIMDIR 极性配反了，不能把这里当原点 */
        g_homing     = 0;
        g_home_phase = 0;
        g_quiet_done = 0;
        SendStr("HOME FAIL\r\n");
      }
      else
      {
        SendStr("LIMIT STOP\r\n");
      }
    }

    /* HOME 状态机（非阻塞）：找限位 -> 退让 -> 清零位置 */
    if (g_homing)
    {
      if ((g_home_phase == 1u) && (g_moving == 0u))
      {
        /* 走满 30.5mm 都没压到限位：限位没接或极性反了，不盲建原点 */
        g_homing     = 0;
        g_home_phase = 0;
        g_quiet_done = 0;
        SendStr("HOME FAIL\r\n");
      }
      else if ((g_home_phase == 2u) && (g_moving == 0u))
      {
        g_home_phase = 3u;
        /* 反向退让，让开关真正脱开（原点位置就定在脱开后的这一点） */
        StartRaw(g_home_axis, g_lim_far_side ? 0u : 1u, HOME_BACKOFF_MM);
      }
      else if ((g_home_phase == 3u) && (g_moving == 0u))
      {
        if (g_home_axis == 'X') g_pos_x_pul = 0;
        else                    g_pos_y_pul = 0;
        g_homing     = 0;
        g_home_phase = 0;
        g_quiet_done = 0;
        SendStr("HOME DONE\r\n");
      }
    }

    if (g_home_abort)
    {
      g_home_abort = 0;
      g_quiet_done = 0;
      SendStr("HOME STOP\r\n");
    }

    if (g_done)
    {
      g_done = 0;
      SendStr("DONE\r\n");
    }

    /* JOG 往返自测：一步走完再走反向，用来判断方向（DIR）到底有没有生效 */
    if ((g_jog_times > 0u) && (g_moving == 0u) && (g_done == 0u))
    {
      if (g_jog_phase & 1u)
      {
        StartMove(g_jog_axis, -g_jog_mm);
      }
      else
      {
        StartMove(g_jog_axis, g_jog_mm);
      }
      g_jog_phase++;
      g_jog_times--;
    }
  }
}
