#include "stm32f10x.h"
#include "DHT11.h"

/* ================= DHT11 单总线驱动 =================
 * DATA -> PA1
 *
 * 时间基准用 Cortex-M3 的 DWT 周期计数器，和主频无关。
 * 注意：本工程主频是 72MHz，如果像常见教程那样用空循环估微秒，
 * 时序会差好几倍，DHT11 会一直读失败，所以这里不用空循环。
 * ==================================================== */

#define DHT11_PORT      GPIOA
#define DHT11_PIN       GPIO_Pin_1

#define REG32(a)          (*(volatile uint32_t *)(a))
#define DEMCR_ADDR        0xE000EDFCu
#define DWT_CTRL_ADDR     0xE0001000u
#define DWT_CYCCNT_ADDR   0xE0001004u

uint8_t DHT11_Raw[5];
uint8_t DHT11_Stage = 0;

static uint32_t s_us_ticks = 72u;

static void DWT_Init(void)
{
    REG32(DEMCR_ADDR) |= (1u << 24);        /* TRCENA */
    REG32(DWT_CYCCNT_ADDR) = 0u;
    REG32(DWT_CTRL_ADDR) |= 1u;             /* CYCCNTENA */
    s_us_ticks = SystemCoreClock / 1000000u;
    if (s_us_ticks == 0u) s_us_ticks = 72u;
}

static void DelayUs(uint32_t us)
{
    uint32_t start = REG32(DWT_CYCCNT_ADDR);
    uint32_t ticks = us * s_us_ticks;
    while ((REG32(DWT_CYCCNT_ADDR) - start) < ticks) { }
}

static void DelayMs(uint32_t ms)
{
    while (ms--) DelayUs(1000u);
}

static void PinOut(void)
{
    GPIO_InitTypeDef g;
    g.GPIO_Pin   = DHT11_PIN;
    g.GPIO_Mode  = GPIO_Mode_Out_PP;
    g.GPIO_Speed = GPIO_Speed_50MHz;
    GPIO_Init(DHT11_PORT, &g);
}

static void PinIn(void)
{
    GPIO_InitTypeDef g;
    g.GPIO_Pin   = DHT11_PIN;
    g.GPIO_Mode  = GPIO_Mode_IPU;      /* 内部上拉约 40k，裸传感器最好再外接 4.7k 到 3.3V */
    g.GPIO_Speed = GPIO_Speed_50MHz;
    GPIO_Init(DHT11_PORT, &g);
}

/* 等待引脚变成 level，超时返回 0 */
static uint8_t WaitLevel(uint8_t level, uint32_t timeout_us)
{
    uint32_t start = REG32(DWT_CYCCNT_ADDR);
    uint32_t limit = timeout_us * s_us_ticks;
    BitAction want = level ? Bit_SET : Bit_RESET;

    while (GPIO_ReadInputDataBit(DHT11_PORT, DHT11_PIN) == want)
    {
        if ((REG32(DWT_CYCCNT_ADDR) - start) > limit) return 0;
    }
    return 1;
}

/* 测量高电平持续了多少微秒，超时返回 0xFFFFFFFF */
static uint32_t HighWidth(void)
{
    uint32_t start = REG32(DWT_CYCCNT_ADDR);
    uint32_t limit = 300u * s_us_ticks;

    while (GPIO_ReadInputDataBit(DHT11_PORT, DHT11_PIN) == Bit_SET)
    {
        if ((REG32(DWT_CYCCNT_ADDR) - start) > limit) return 0xFFFFFFFFu;
    }
    return (REG32(DWT_CYCCNT_ADDR) - start) / s_us_ticks;
}

void DHT11_Init(void)
{
    GPIO_InitTypeDef g;

    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA, ENABLE);
    DWT_Init();

    g.GPIO_Pin   = DHT11_PIN;
    g.GPIO_Mode  = GPIO_Mode_IPU;
    g.GPIO_Speed = GPIO_Speed_50MHz;
    GPIO_Init(DHT11_PORT, &g);

    DelayMs(1200);          /* DHT11 上电后至少要稳定 1s */
}

uint8_t DHT11_Read(void)
{
    uint8_t  i, j;
    uint32_t w;

    DHT11_Stage = 0;
    for (i = 0; i < 5; i++) DHT11_Raw[i] = 0;

    /* 主机起始信号：拉低 >18ms，然后释放 */
    PinOut();
    GPIO_ResetBits(DHT11_PORT, DHT11_PIN);
    DelayMs(20);
    GPIO_SetBits(DHT11_PORT, DHT11_PIN);
    PinIn();
    DelayUs(30);

    DHT11_Stage = 1;
    if (!WaitLevel(1, 2000)) return 0;      /* 等传感器把总线拉低（应答）*/
    DHT11_Stage = 2;
    if (!WaitLevel(0, 2000)) return 0;      /* 80us 低电平结束 */
    DHT11_Stage = 3;
    if (!WaitLevel(1, 2000)) return 0;      /* 80us 高电平结束 */

    DHT11_Stage = 4;
    for (i = 0; i < 5; i++)
    {
        for (j = 0; j < 8; j++)
        {
            if (!WaitLevel(0, 2000)) return 0;      /* 本位的 50us 低电平结束 */
            w = HighWidth();
            if (w == 0xFFFFFFFFu) return 0;
            DHT11_Raw[i] <<= 1;
            if (w > 40u) DHT11_Raw[i] |= 1u;        /* 26~28us = 0，70us = 1 */
        }
    }

    DHT11_Stage = 5;
    if ((uint8_t)(DHT11_Raw[0] + DHT11_Raw[1] + DHT11_Raw[2] + DHT11_Raw[3]) != DHT11_Raw[4])
        return 0;

    DHT11_Stage = 6;
    return 1;
}
