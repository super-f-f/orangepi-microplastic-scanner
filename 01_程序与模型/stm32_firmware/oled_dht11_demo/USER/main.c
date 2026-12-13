/* STM32F103C8T6 + I2C OLED(SSD1306) + DHT11 温湿度
 * 同时把结果从 USART1 打印到电脑串口（115200 8N1）
 *
 * ======================== 接线 ========================
 * OLED    VCC -> 3.3V     GND -> GND     SCL -> PB6     SDA -> PB7
 * DHT11   VCC -> 3.3V     GND -> GND     DATA -> PA1   （DATA 建议 4.7k 上拉到 3.3V）
 * USB-TTL RXD -> PA9(TX)  GND -> GND    （只想看打印时接这两根就够）
 *
 * ====================== 本版重要修改 ======================
 * 1) 本工程 SYSCLK = 72MHz。上一版微秒延时按 8MHz 空循环估算，实际快了约 9 倍，
 *    DHT11 的单总线时序完全被打乱，所以一直读失败。
 *    现在改用 Cortex-M3 的 DWT 周期计数器做微秒延时，与主频无关。
 * 2) 新增 USART1（PA9/PA10，115200）打印，可在电脑串口助手里看原始数据。
 * 3) OLED 上同时显示原始 5 字节和失败阶段，方便定位问题。
 */
#include "stm32f10x.h"
#include "stm32f10x_gpio.h"
#include "stm32f10x_rcc.h"
#include "stm32f10x_i2c.h"
#include "stm32f10x_usart.h"

/* ---------------- 引脚 ---------------- */
#define DHT_PORT        GPIOA
#define DHT_PIN         GPIO_Pin_1
#define LED_PORT        GPIOC
#define LED_PIN         GPIO_Pin_13
#define OLED_ADDR       0x3C
#define OLED_I2C        I2C1

/* ================= DWT 微秒延时（与主频无关） ================= */
#define REG32(a)          (*(volatile uint32_t *)(a))
#define DEMCR_ADDR        0xE000EDFCu
#define DWT_CTRL_ADDR     0xE0001000u
#define DWT_CYCCNT_ADDR   0xE0001004u

static uint32_t g_us_ticks = 72u;

static void Delay_Init(void)
{
    REG32(DEMCR_ADDR) |= (1u << 24);      /* TRCENA  打开跟踪 */
    REG32(DWT_CYCCNT_ADDR) = 0u;
    REG32(DWT_CTRL_ADDR) |= 1u;           /* CYCCNTENA 使能周期计数 */
    g_us_ticks = SystemCoreClock / 1000000u;
    if (g_us_ticks == 0u) g_us_ticks = 72u;
}

static void Delay_us(uint32_t us)
{
    uint32_t start = REG32(DWT_CYCCNT_ADDR);
    uint32_t ticks = us * g_us_ticks;
    while ((REG32(DWT_CYCCNT_ADDR) - start) < ticks) { }
}

static void Delay_ms(uint32_t ms)
{
    while (ms--) Delay_us(1000u);
}

/* ================= 串口 USART1：PA9=TX PA10=RX ================= */
static void USART1_Config(void)
{
    GPIO_InitTypeDef gpio;
    USART_InitTypeDef usart;

    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_USART1, ENABLE);

    gpio.GPIO_Pin   = GPIO_Pin_9;
    gpio.GPIO_Mode  = GPIO_Mode_AF_PP;
    gpio.GPIO_Speed = GPIO_Speed_50MHz;
    GPIO_Init(GPIOA, &gpio);

    gpio.GPIO_Pin  = GPIO_Pin_10;
    gpio.GPIO_Mode = GPIO_Mode_IN_FLOATING;
    GPIO_Init(GPIOA, &gpio);

    usart.USART_BaudRate            = 115200;
    usart.USART_WordLength          = USART_WordLength_8b;
    usart.USART_StopBits            = USART_StopBits_1;
    usart.USART_Parity              = USART_Parity_No;
    usart.USART_HardwareFlowControl = USART_HardwareFlowControl_None;
    usart.USART_Mode                = USART_Mode_Rx | USART_Mode_Tx;
    USART_Init(USART1, &usart);
    USART_Cmd(USART1, ENABLE);
}

static void UART_PutChar(char c)
{
    while (USART_GetFlagStatus(USART1, USART_FLAG_TXE) == RESET) { }
    USART_SendData(USART1, (uint16_t)c);
}

static void UART_Puts(const char *s)
{
    while (*s) UART_PutChar(*s++);
}

static void UART_PutInt(uint32_t v)
{
    char b[12];
    int  i = 0;
    if (v == 0u) { UART_PutChar('0'); return; }
    while (v) { b[i++] = (char)('0' + (v % 10u)); v /= 10u; }
    while (i) UART_PutChar(b[--i]);
}

static void UART_PutHex2(uint8_t v)
{
    const char *hx = "0123456789ABCDEF";
    UART_PutChar(hx[(v >> 4) & 0x0F]);
    UART_PutChar(hx[v & 0x0F]);
}

/* ================= 字符串小工具 ================= */
static void StrSet(char *d, const char *s)
{
    while (*s) *d++ = *s++;
    *d = 0;
}

static void StrCat(char *d, const char *s)
{
    while (*d) d++;
    while (*s) *d++ = *s++;
    *d = 0;
}

static void StrCatInt(char *d, uint32_t v)
{
    char t[12];
    char c[2];
    int  i = 0;
    if (v == 0u) { StrCat(d, "0"); return; }
    while (v) { t[i++] = (char)('0' + (v % 10u)); v /= 10u; }
    c[1] = 0;
    while (i) { c[0] = t[--i]; StrCat(d, c); }
}

static void StrCatHex2(char *d, uint8_t v)
{
    const char *hx = "0123456789ABCDEF";
    char c[3];
    c[0] = hx[(v >> 4) & 0x0F];
    c[1] = hx[v & 0x0F];
    c[2] = 0;
    StrCat(d, c);
}

/* ================= I2C1 + OLED ================= */
static void I2C1_Config(void)
{
    GPIO_InitTypeDef gpio;
    I2C_InitTypeDef  i2c;

    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOB, ENABLE);
    RCC_APB1PeriphClockCmd(RCC_APB1Periph_I2C1, ENABLE);

    gpio.GPIO_Pin   = GPIO_Pin_6 | GPIO_Pin_7;
    gpio.GPIO_Speed = GPIO_Speed_50MHz;
    gpio.GPIO_Mode  = GPIO_Mode_AF_OD;
    GPIO_Init(GPIOB, &gpio);

    I2C_DeInit(OLED_I2C);
    i2c.I2C_Mode                = I2C_Mode_I2C;
    i2c.I2C_DutyCycle           = I2C_DutyCycle_2;
    i2c.I2C_OwnAddress1         = 0x00;
    i2c.I2C_Ack                 = I2C_Ack_Enable;
    i2c.I2C_AcknowledgedAddress = I2C_AcknowledgedAddress_7bit;
    i2c.I2C_ClockSpeed          = 100000;
    I2C_Init(OLED_I2C, &i2c);
    I2C_Cmd(OLED_I2C, ENABLE);
}

static void I2C_Write(uint8_t addr, uint8_t *data, uint8_t len)
{
    uint8_t i;
    uint32_t guard;

    while (I2C_GetFlagStatus(OLED_I2C, I2C_FLAG_BUSY)) { }

    I2C_GenerateSTART(OLED_I2C, ENABLE);
    guard = 100000u;
    while (!I2C_CheckEvent(OLED_I2C, I2C_EVENT_MASTER_MODE_SELECT))
        if (--guard == 0u) { I2C_GenerateSTOP(OLED_I2C, ENABLE); return; }

    I2C_Send7bitAddress(OLED_I2C, (uint8_t)(addr << 1), I2C_Direction_Transmitter);
    guard = 100000u;
    while (!I2C_CheckEvent(OLED_I2C, I2C_EVENT_MASTER_TRANSMITTER_MODE_SELECTED))
        if (--guard == 0u) { I2C_GenerateSTOP(OLED_I2C, ENABLE); return; }

    for (i = 0; i < len; i++)
    {
        I2C_SendData(OLED_I2C, data[i]);
        guard = 100000u;
        while (!I2C_CheckEvent(OLED_I2C, I2C_EVENT_MASTER_BYTE_TRANSMITTED))
            if (--guard == 0u) { I2C_GenerateSTOP(OLED_I2C, ENABLE); return; }
    }

    I2C_GenerateSTOP(OLED_I2C, ENABLE);
}

static void OLED_Command(uint8_t cmd)
{
    uint8_t p[2];
    p[0] = 0x00;
    p[1] = cmd;
    I2C_Write(OLED_ADDR, p, 2);
}

static void OLED_Glyph(const uint8_t *g)
{
    uint8_t buf[7];
    uint8_t i;
    buf[0] = 0x40;
    for (i = 0; i < 5; i++) buf[1 + i] = g[i];
    buf[6] = 0x00;
    I2C_Write(OLED_ADDR, buf, 7);
}

static void OLED_Init(void)
{
    Delay_ms(150);
    OLED_Command(0xAE);
    OLED_Command(0x20); OLED_Command(0x00);
    OLED_Command(0xB0);
    OLED_Command(0xC8);
    OLED_Command(0x00);
    OLED_Command(0x10);
    OLED_Command(0x40);
    OLED_Command(0x81); OLED_Command(0x7F);
    OLED_Command(0xA1);
    OLED_Command(0xA6);
    OLED_Command(0xA8); OLED_Command(0x3F);
    OLED_Command(0xA4);
    OLED_Command(0xD3); OLED_Command(0x00);
    OLED_Command(0xD5); OLED_Command(0x80);
    OLED_Command(0xD9); OLED_Command(0xF1);
    OLED_Command(0xDA); OLED_Command(0x12);
    OLED_Command(0xDB); OLED_Command(0x40);
    OLED_Command(0x8D); OLED_Command(0x14);
    OLED_Command(0xAF);
    Delay_ms(50);
}

/* 5x7 字库，ASCII 0x20 - 0x5F */
static const uint8_t Font5x7[64][5] = {
    {0x00,0x00,0x00,0x00,0x00}, /* space */
    {0x00,0x00,0x5F,0x00,0x00}, /* ! */
    {0x00,0x07,0x00,0x07,0x00}, /* " */
    {0x14,0x7F,0x14,0x7F,0x14}, /* # */
    {0x24,0x2A,0x7F,0x2A,0x12}, /* $ */
    {0x23,0x13,0x08,0x64,0x62}, /* % */
    {0x36,0x49,0x55,0x22,0x50}, /* & */
    {0x00,0x05,0x03,0x00,0x00}, /* ' */
    {0x00,0x1C,0x22,0x41,0x00}, /* ( */
    {0x00,0x41,0x22,0x1C,0x00}, /* ) */
    {0x14,0x08,0x3E,0x08,0x14}, /* * */
    {0x08,0x08,0x3E,0x08,0x08}, /* + */
    {0x00,0x50,0x30,0x00,0x00}, /* , */
    {0x08,0x08,0x08,0x08,0x08}, /* - */
    {0x00,0x60,0x60,0x00,0x00}, /* . */
    {0x20,0x10,0x08,0x04,0x02}, /* / */
    {0x3E,0x51,0x49,0x45,0x3E}, /* 0 */
    {0x00,0x42,0x7F,0x40,0x00}, /* 1 */
    {0x42,0x61,0x51,0x49,0x46}, /* 2 */
    {0x21,0x41,0x45,0x4B,0x31}, /* 3 */
    {0x18,0x14,0x12,0x7F,0x10}, /* 4 */
    {0x27,0x45,0x45,0x45,0x39}, /* 5 */
    {0x3C,0x4A,0x49,0x49,0x30}, /* 6 */
    {0x01,0x71,0x09,0x05,0x03}, /* 7 */
    {0x36,0x49,0x49,0x49,0x36}, /* 8 */
    {0x06,0x49,0x49,0x29,0x1E}, /* 9 */
    {0x00,0x36,0x36,0x00,0x00}, /* : */
    {0x00,0x56,0x36,0x00,0x00}, /* ; */
    {0x08,0x14,0x22,0x41,0x00}, /* < */
    {0x14,0x14,0x14,0x14,0x14}, /* = */
    {0x00,0x41,0x22,0x14,0x08}, /* > */
    {0x02,0x01,0x51,0x09,0x06}, /* ? */
    {0x32,0x49,0x79,0x41,0x3E}, /* @ */
    {0x7E,0x11,0x11,0x11,0x7E}, /* A */
    {0x7F,0x49,0x49,0x49,0x36}, /* B */
    {0x3E,0x41,0x41,0x41,0x22}, /* C */
    {0x7F,0x41,0x41,0x22,0x1C}, /* D */
    {0x7F,0x49,0x49,0x49,0x41}, /* E */
    {0x7F,0x09,0x09,0x01,0x01}, /* F */
    {0x3E,0x41,0x49,0x49,0x7A}, /* G */
    {0x7F,0x08,0x08,0x08,0x7F}, /* H */
    {0x00,0x41,0x7F,0x41,0x00}, /* I */
    {0x20,0x40,0x41,0x3F,0x01}, /* J */
    {0x7F,0x08,0x14,0x22,0x41}, /* K */
    {0x7F,0x40,0x40,0x40,0x40}, /* L */
    {0x7F,0x02,0x0C,0x02,0x7F}, /* M */
    {0x7F,0x04,0x08,0x10,0x7F}, /* N */
    {0x3E,0x41,0x41,0x41,0x3E}, /* O */
    {0x7F,0x09,0x09,0x09,0x06}, /* P */
    {0x3E,0x41,0x51,0x21,0x5E}, /* Q */
    {0x7F,0x09,0x19,0x29,0x46}, /* R */
    {0x46,0x49,0x49,0x49,0x31}, /* S */
    {0x01,0x01,0x7F,0x01,0x01}, /* T */
    {0x3F,0x40,0x40,0x40,0x3F}, /* U */
    {0x1F,0x20,0x40,0x20,0x1F}, /* V */
    {0x7F,0x20,0x18,0x20,0x7F}, /* W */
    {0x63,0x14,0x08,0x14,0x63}, /* X */
    {0x03,0x04,0x78,0x04,0x03}, /* Y */
    {0x61,0x51,0x49,0x45,0x43}, /* Z */
    {0x00,0x7F,0x41,0x41,0x00}, /* [ */
    {0x02,0x04,0x08,0x10,0x20}, /* backslash */
    {0x00,0x41,0x41,0x7F,0x00}, /* ] */
    {0x04,0x02,0x01,0x02,0x04}  /* ^ */
};

/* 每页显示一行；line：0 或 1（每行 21 个字符，6 像素宽） */
static void OLED_Print(uint8_t page, uint8_t line, const char *s)
{
    uint8_t i;
    uint8_t col = (uint8_t)(line * 64);
    uint8_t maxchars = (uint8_t)((128u - col) / 6u);
    uint8_t ended = 0;
    char    c;

    OLED_Command((uint8_t)(0xB0 + page));
    OLED_Command((uint8_t)(0x00 | (col & 0x0F)));
    OLED_Command((uint8_t)(0x10 | ((col >> 4) & 0x0F)));

    for (i = 0; i < maxchars; i++)
    {
        if (!ended)
        {
            c = s[i];
            if (c == 0) { ended = 1; c = ' '; }
        }
        else
        {
            c = ' ';
        }
        if (c < 0x20 || c > 0x5F) c = ' ';
        OLED_Glyph(Font5x7[(uint8_t)(c - 0x20)]);
    }
}

static void OLED_Clear(void)
{
    uint8_t page;
    uint8_t i;
    for (page = 0; page < 8; page++)
    {
        OLED_Command((uint8_t)(0xB0 + page));
        OLED_Command(0x00);
        OLED_Command(0x10);
        for (i = 0; i < 21; i++)
            OLED_Glyph(Font5x7[0]);
    }
}

/* ================= DHT11 单总线 ================= */
static uint8_t g_raw[5];
static uint8_t g_stage;

static void DHT_PinOut(void)
{
    GPIO_InitTypeDef g;
    g.GPIO_Pin   = DHT_PIN;
    g.GPIO_Mode  = GPIO_Mode_Out_PP;
    g.GPIO_Speed = GPIO_Speed_50MHz;
    GPIO_Init(DHT_PORT, &g);
}

static void DHT_PinIn(void)
{
    GPIO_InitTypeDef g;
    g.GPIO_Pin   = DHT_PIN;
    g.GPIO_Mode  = GPIO_Mode_IPU;      /* 内部上拉 ~40k，最好再外接 4.7k */
    g.GPIO_Speed = GPIO_Speed_50MHz;
    GPIO_Init(DHT_PORT, &g);
}

/* 等待引脚变成 level，超时返回 0 */
static uint8_t DHT_WaitLevel(uint8_t level, uint32_t timeout_us)
{
    uint32_t start = REG32(DWT_CYCCNT_ADDR);
    uint32_t limit = timeout_us * g_us_ticks;
    BitAction want  = level ? Bit_SET : Bit_RESET;

    while (GPIO_ReadInputDataBit(DHT_PORT, DHT_PIN) == want)
    {
        if ((REG32(DWT_CYCCNT_ADDR) - start) > limit) return 0;
    }
    return 1;
}

/* 测量高电平宽度（微秒）；超时返回 0xFFFFFFFF */
static uint32_t DHT_HighWidth(void)
{
    uint32_t start = REG32(DWT_CYCCNT_ADDR);
    uint32_t limit = 300u * g_us_ticks;
    uint32_t d;

    while (GPIO_ReadInputDataBit(DHT_PORT, DHT_PIN) == Bit_SET)
    {
        if ((REG32(DWT_CYCCNT_ADDR) - start) > limit) return 0xFFFFFFFFu;
    }
    d = REG32(DWT_CYCCNT_ADDR) - start;
    return d / g_us_ticks;
}

/* 成功返回 1；g_stage 记录失败位置 */
static uint8_t DHT_Read(void)
{
    uint8_t  i, j;
    uint32_t w;

    g_stage = 0;
    for (i = 0; i < 5; i++) g_raw[i] = 0;

    DHT_PinOut();
    GPIO_ResetBits(DHT_PORT, DHT_PIN);
    Delay_ms(20);                       /* 起始信号：拉低 >18ms */
    GPIO_SetBits(DHT_PORT, DHT_PIN);
    DHT_PinIn();                        /* 释放总线 */
    Delay_us(30);

    g_stage = 1;
    if (!DHT_WaitLevel(1, 2000)) return 0;   /* 传感器拉低应答 */
    g_stage = 2;
    if (!DHT_WaitLevel(0, 2000)) return 0;   /* 80us 低电平结束 */
    g_stage = 3;
    if (!DHT_WaitLevel(1, 2000)) return 0;   /* 80us 高电平结束 */

    g_stage = 4;
    for (i = 0; i < 5; i++)
    {
        for (j = 0; j < 8; j++)
        {
            if (!DHT_WaitLevel(0, 2000)) return 0;  /* 本位的 50us 低电平结束 */
            w = DHT_HighWidth();
            if (w == 0xFFFFFFFFu) return 0;
            g_raw[i] <<= 1;
            if (w > 40u) g_raw[i] |= 1u;            /* 26~28us=0，70us=1 */
        }
    }

    g_stage = 5;
    if ((uint8_t)(g_raw[0] + g_raw[1] + g_raw[2] + g_raw[3]) != g_raw[4]) return 0;

    g_stage = 6;
    return 1;
}

/* ================= 主程序 ================= */
int main(void)
{
    GPIO_InitTypeDef led;
    char    line[24];
    uint8_t ok;
    uint8_t i;
    uint32_t cnt = 0;

    Delay_Init();

    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_GPIOC, ENABLE);
    led.GPIO_Pin   = LED_PIN;
    led.GPIO_Mode  = GPIO_Mode_Out_PP;
    led.GPIO_Speed = GPIO_Speed_50MHz;
    GPIO_Init(LED_PORT, &led);
    GPIO_SetBits(LED_PORT, LED_PIN);        /* 灭 */

    DHT_PinIn();                            /* 先让总线为高 */

    USART1_Config();
    I2C1_Config();
    OLED_Init();
    OLED_Clear();

    UART_Puts("\r\n\r\n===== STM32F103C8  OLED + DHT11 =====\r\n");
    UART_Puts("SYSCLK = ");
    UART_PutInt((uint32_t)(SystemCoreClock / 1000000u));
    UART_Puts(" MHz,  USART1 = 115200 8N1\r\n");
    UART_Puts("OLED: PB6=SCL PB7=SDA(0x3C)   DHT11: PA1\r\n");
    UART_Puts("--------------------------------------\r\n");
    UART_Puts("waiting for DHT11 to settle 1.5s ...\r\n");

    Delay_ms(1500);                         /* DHT11 上电稳定 */

    OLED_Print(0, 0, "STM32 OLED+DHT11");
    OLED_Print(2, 0, "waiting sensor");
    Delay_ms(800);

    while (1)
    {
        ok = DHT_Read();
        cnt++;

        /* ---------- 串口打印 ---------- */
        UART_Puts("#");
        UART_PutInt(cnt);
        UART_Puts("  raw = ");
        for (i = 0; i < 5; i++)
        {
            UART_PutHex2(g_raw[i]);
            UART_PutChar(' ');
        }
        if (ok)
        {
            UART_Puts(" ->  T=");
            UART_PutInt(g_raw[2]);
            UART_Puts(".");
            UART_PutInt(g_raw[3]);
            UART_Puts("C  H=");
            UART_PutInt(g_raw[0]);
            UART_Puts(".");
            UART_PutInt(g_raw[1]);
            UART_Puts("%  OK\r\n");
        }
        else
        {
            UART_Puts(" ->  FAIL at stage ");
            UART_PutInt(g_stage);
            UART_Puts("\r\n");
        }

        /* ---------- OLED 显示 ---------- */
        StrSet(line, "TEMP ");
        if (ok) { StrCatInt(line, g_raw[2]); StrCat(line, "."); StrCatInt(line, g_raw[3]); StrCat(line, " C"); }
        else    { StrCat(line, "--"); }
        OLED_Print(0, 0, line);

        StrSet(line, "HUMI ");
        if (ok) { StrCatInt(line, g_raw[0]); StrCat(line, "."); StrCatInt(line, g_raw[1]); StrCat(line, " %"); }
        else    { StrCat(line, "--"); }
        OLED_Print(2, 0, line);

        StrSet(line, "RAW ");
        for (i = 0; i < 5; i++)
        {
            StrCatHex2(line, g_raw[i]);
            if (i != 4) StrCat(line, " ");
        }
        OLED_Print(4, 0, line);

        if (ok) { StrSet(line, "STATUS OK"); }
        else
        {
            StrSet(line, "FAIL S");
            StrCatInt(line, g_stage);
            if (g_stage == 1 || g_stage == 2 || g_stage == 3) StrCat(line, " NO REPLY");
            else if (g_stage == 5) StrCat(line, " CHECKSUM");
        }
        OLED_Print(6, 0, line);

        /* ---------- LED：读到就亮 ---------- */
        if (ok) GPIO_ResetBits(LED_PORT, LED_PIN);
        else    GPIO_SetBits(LED_PORT, LED_PIN);

        Delay_ms(2000);
    }
}
