/* main.c —— STM32F103C8T6 蓝板 · USB 虚拟串口（CDC）+ 行协议
 *
 * 主机（香橙派 / PC）发一行，板子回一行，均以 \r\n 结尾。
 *
 *   PING              -> PONG
 *   STATUS?           -> STATUS READY
 *   POS?              -> POS 0.000 0.000
 *   MOVE X 2.5        -> OK MOVE  然后 DONE
 *   STOP              -> OK STOP
 *   其他              -> ERR UNKNOWN
 *
 * 枚举完成后主动发一次 READY。
 * PC13 心跳灯每 500ms 翻转一次，说明程序在跑。
 */
#include "stm32f10x.h"
#include "usb_lib.h"
#include "usb_desc.h"
#include "usb_pwr.h"
#include "usb_prop.h"
#include "hw_config.h"
#include "cdc_app.h"
#include <string.h>

#define LINE_MAX        80

/* 机械换算：DM422C 1600 细分 + 丝杠导程 1mm  ->  1600 脉冲/mm */
#define PULSES_PER_MM   1600.0f

static char    g_line[LINE_MAX];
static uint8_t g_line_len = 0;

/* -------------------------------------------------------------------------- */
static void SendStr(const char *s)
{
  CDC_Send((const uint8_t *)s, (uint16_t)strlen(s));
}

/* 极简 atof：只认 [+-]数字[.数字] */
static float ParseFloat(const char *p)
{
  float v = 0.0f;
  float frac = 0.0f;
  float div = 1.0f;
  uint8_t neg = 0;

  if (*p == '-') { neg = 1; p++; }
  else if (*p == '+') { p++; }

  while (*p >= '0' && *p <= '9')
  {
    v = v * 10.0f + (float)(*p - '0');
    p++;
  }

  if (*p == '.')
  {
    p++;
    while (*p >= '0' && *p <= '9')
    {
      div *= 10.0f;
      frac = frac * 10.0f + (float)(*p - '0');
      p++;
    }
    v += frac / div;
  }

  return neg ? -v : v;
}

/* -------------------------------------------------------------------------- */
static void HandleLine(char *s)
{
  char *e;

  /* 去掉首尾空白 */
  while (*s == ' ' || *s == '\t') s++;
  e = s + strlen(s);
  while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n'))
  {
    *--e = '\0';
  }
  if (*s == '\0') return;

  if (strcmp(s, "PING") == 0)
  {
    SendStr("PONG\r\n");
    return;
  }

  if (strcmp(s, "STATUS?") == 0)
  {
    SendStr("STATUS READY\r\n");
    return;
  }

  if (strcmp(s, "POS?") == 0)
  {
    /* 还没有电机和驱动器，坐标先固定返回 0 */
    SendStr("POS 0.000 0.000\r\n");
    return;
  }

  if (strcmp(s, "STOP") == 0)
  {
    SendStr("OK STOP\r\n");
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

      /* 本阶段还没有驱动器，只验证通信；脉冲数为 mm * 1600 */
      (void)mm;
      (void)PULSES_PER_MM;

      SendStr("OK MOVE\r\n");
      Delay_ms(50);
      SendStr("DONE\r\n");
    }
    else
    {
      SendStr("ERR AXIS\r\n");
    }
    return;
  }

  SendStr("ERR UNKNOWN\r\n");
}

/* -------------------------------------------------------------------------- */
int main(void)
{
  uint8_t  announced = 0;
  uint32_t led_cnt = 0;
  uint32_t alive_cnt = 0;
  uint32_t rx_pulse = 0;
  uint8_t  led_lit = 0;

  Set_System();
  Set_USBClock();
  USB_Interrupts_Config();

  USB_Init();

  while (1)
  {
    int c;

    /* 主机把设备配置好之后，主动报一次 READY */
    if (!announced && (bDeviceState == CONFIGURED))
    {
      Delay_ms(300);
      SendStr("READY\r\n");
      announced = 1;
    }

    /* 收字节、按行处理 */
    while ((c = CDC_RxGetByte()) >= 0)
    {
      rx_pulse = 200;          /* 收到数据 -> PC13 亮 200ms（诊断用） */

      if (c == '\n' || c == '\r')
      {
        if (g_line_len > 0)
        {
          g_line[g_line_len] = '\0';
          HandleLine(g_line);
          g_line_len = 0;
        }
      }
      else if (g_line_len < (LINE_MAX - 1))
      {
        g_line[g_line_len++] = (char)c;
      }
    }

    /* 每 1 秒报一次 ALIVE：用来确认"设备 -> 主机"方向通不通 */
    if (announced)
    {
      alive_cnt++;
      if (alive_cnt >= 1000)
      {
        alive_cnt = 0;
        SendStr("ALIVE\r\n");
      }
    }

    /* 收到数据优先亮灯；否则 500ms 心跳翻转 */
    if (rx_pulse > 0)
    {
      rx_pulse--;
      led_lit = 1;
    }
    else
    {
      led_cnt++;
      if (led_cnt >= 500)
      {
        led_cnt = 0;
        led_lit = (uint8_t)(!led_lit);
      }
    }

    if (led_lit)
    {
      GPIO_ResetBits(GPIOC, GPIO_Pin_13);   /* 低电平点亮 */
    }
    else
    {
      GPIO_SetBits(GPIOC, GPIO_Pin_13);
    }

    Delay_ms(1);
  }
}
