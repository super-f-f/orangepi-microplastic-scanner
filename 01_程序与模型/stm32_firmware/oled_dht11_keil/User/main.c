/* ==========================================================================
 * STM32F103C8T6   OLED (software I2C)  +  DHT11  +  UART report to Orange Pi
 *
 * Wiring:
 *   OLED    VCC -> 3.3V   GND -> GND   SCL / SDA -> auto detected (see below)
 *   DHT11   VCC -> 3.3V   GND -> GND   DATA -> PA1
 *   UART1   PA9  = TX  ->  Pi 40pin pin 10 (URXD0)
 *           PA10 = RX  <-  Pi 40pin pin 8  (UTXD0)
 *           115200 8N1
 *   LED     PC13, low = DHT11 read OK
 *
 * 2026-10-18 change: the OLED pins are now auto-detected at boot instead of
 * being hard-wired to PB6/PB7. The firmware tries PB6/PB7, PB8/PB9,
 * PB10/PB11 and PB12/PB13, first reads the idle level of both lines (to tell
 * "no module / no pull-up" apart from "wrong pins"), then sweeps every I2C
 * address and reports everything over UART:
 *
 *     [OLED] PB6/PB7 idle SCL=1 SDA=1
 *     [OLED]   ACK 8bit=0x78 (7bit 0x3C)
 *     [OLED] picked PB6/PB7 addr=0x78
 *
 * If nothing answers:  [OLED] NO DEVICE FOUND
 *
 * The DHT11 lines below are unchanged, so existing parsers still work:
 *     #N  raw = 2A 00 16 01 41  ->  T=22.1C  H=42.0%   OK
 * ========================================================================== */
#include "stm32f10x.h"
#include "stm32f10x_usart.h"
#include "Delay.h"
#include "OLED.h"
#include "DHT11.h"

#define OLED_CAND_COUNT 4

/* Set to 0 to drop the OLED completely (sensor + serial only).
 * Set back to 1 once the panel is sorted out. */
#define OLED_ENABLE 0

/* Set to 1 to keep the panel flashing "entire display ON/OFF" forever.
 * That test only sends command 0xA5/0xA4, no RAM data, so it proves whether
 * the glass + charge pump work at all. Set to 0 for normal operation. */
#define OLED_TEST_LOOP 0

static const uint16_t OLED_CAND_PINS[OLED_CAND_COUNT][2] = {
	{ GPIO_Pin_6,  GPIO_Pin_7  },	/* PB6  / PB7  */
	{ GPIO_Pin_8,  GPIO_Pin_9  },	/* PB8  / PB9  (tutorial default) */
	{ GPIO_Pin_10, GPIO_Pin_11 },	/* PB10 / PB11 (I2C2 pins) */
	{ GPIO_Pin_12, GPIO_Pin_13 },	/* PB12 / PB13 */
};

static const char *const OLED_CAND_NAME[OLED_CAND_COUNT] = {
	"PB6/PB7", "PB8/PB9", "PB10/PB11", "PB12/PB13"
};

static uint8_t oled_ok = 0;

/* ---------------- USART1: PA9 = TX, PA10 = RX ---------------- */
static void USART1_Init(void)
{
	GPIO_InitTypeDef GPIO_InitStructure;
	USART_InitTypeDef USART_InitStructure;

	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_USART1, ENABLE);

	GPIO_InitStructure.GPIO_Pin   = GPIO_Pin_9;
	GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_AF_PP;
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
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
	USART_Cmd(USART1, ENABLE);
}

static void Serial_PutChar(char c)
{
	while (USART_GetFlagStatus(USART1, USART_FLAG_TXE) == RESET) { }
	USART_SendData(USART1, (uint16_t)c);
}

static void Serial_Print(const char *s)
{
	while (*s) Serial_PutChar(*s++);
}

static void Serial_PrintNum(uint32_t v)
{
	char b[12];
	int  i = 0;
	if (v == 0u) { Serial_PutChar('0'); return; }
	while (v) { b[i++] = (char)('0' + (v % 10u)); v /= 10u; }
	while (i) Serial_PutChar(b[--i]);
}

static void Serial_PrintHex2(uint8_t v)
{
	const char *hx = "0123456789ABCDEF";
	Serial_PutChar(hx[(v >> 4) & 0x0F]);
	Serial_PutChar(hx[v & 0x0F]);
}

/* ---------------- OLED auto detection ---------------- */
static uint8_t OLED_AutoDetect(void)
{
	uint8_t i;
	uint16_t addr;
	uint8_t scl_lvl;
	uint8_t sda_lvl;
	uint8_t hits;
	uint8_t found_any = 0;
	uint8_t pick_pair  = 0;
	uint8_t pick_addr  = 0x78;

	Serial_Print("[OLED] scan start\r\n");

	for (i = 0; i < OLED_CAND_COUNT; i++)
	{
		OLED_SetBus(OLED_CAND_PINS[i][0], OLED_CAND_PINS[i][1]);
		OLED_BusIdle(&scl_lvl, &sda_lvl);

		Serial_Print("[OLED] ");
		Serial_Print(OLED_CAND_NAME[i]);
		Serial_Print(" idle SCL=");
		Serial_PrintNum(scl_lvl);
		Serial_Print(" SDA=");
		Serial_PrintNum(sda_lvl);

		if (scl_lvl == 0 || sda_lvl == 0)
		{
			Serial_Print(" (NO PULLUP / NO POWER)\r\n");
			continue;
		}
		Serial_Print("\r\n");

		hits = 0;
		for (addr = 0x02; addr <= 0xFE; addr += 2)		/* 8-bit write addresses */
		{
			if (OLED_ProbeAddr((uint8_t)addr))
			{
				Serial_Print("[OLED]   ACK 8bit=0x");
				Serial_PrintHex2((uint8_t)addr);
				Serial_Print(" (7bit 0x");
				Serial_PrintHex2((uint8_t)(addr >> 1));
				Serial_Print(")\r\n");
				hits++;
				if (!found_any)
				{
					found_any = 1;
					pick_pair = i;
					pick_addr = (uint8_t)addr;
				}
				if (hits >= 4)		/* safety: never spew forever */
				{
					Serial_Print("[OLED]   (more than 4 answers, scan stopped)\r\n");
					break;
				}
			}
		}
		if (hits == 0)
		{
			Serial_Print("[OLED]   no ACK\r\n");
		}
	}

	if (!found_any)
	{
		Serial_Print("[OLED] NO DEVICE FOUND\r\n");
		return 0;
	}

	OLED_SetBus(OLED_CAND_PINS[pick_pair][0], OLED_CAND_PINS[pick_pair][1]);
	OLED_SetAddr(pick_addr);

	Serial_Print("[OLED] picked ");
	Serial_Print(OLED_CAND_NAME[pick_pair]);
	Serial_Print(" addr=0x");
	Serial_PrintHex2(pick_addr);
	Serial_Print("\r\n");

	OLED_Init();
	OLED_Clear();

	Serial_Print("[OLED] init done, NACK bytes = ");
	Serial_PrintNum((uint32_t)OLED_GetNackCount());
	Serial_Print("\r\n");

#if OLED_TEST_LOOP
	{
		Serial_Print("[OLED] TEST LOOP: 0xA5 (all pixels on) / 0xA4, 1 s each\r\n");
		while (1)
		{
			OLED_WriteCommand(0xA5);		/* entire display ON  */
			Delay_ms(1000);
			OLED_WriteCommand(0xA4);		/* back to RAM content */
			Delay_ms(1000);
		}
	}
#else
	/* visible self test: all pixels on, then a checkerboard */
	OLED_ResetNackCount();
	OLED_Fill(0xFF);
	Serial_Print("[OLED] fill 0xFF, NACK bytes = ");
	Serial_PrintNum((uint32_t)OLED_GetNackCount());
	Serial_Print("\r\n");
	Delay_ms(1500);

	OLED_Fill(0x55);
	Delay_ms(600);
	OLED_Clear();
#endif

	return 1;
}

/* ---------------- main ---------------- */
int main(void)
{
	GPIO_InitTypeDef GPIO_InitStructure;
	uint8_t ok;
	uint8_t i;
	uint8_t cnt = 0;

	/* LED: PC13, active low, lit while DHT11 reads OK */
	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOC, ENABLE);
	GPIO_InitStructure.GPIO_Pin   = GPIO_Pin_13;
	GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_Out_PP;
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
	GPIO_Init(GPIOC, &GPIO_InitStructure);
	GPIO_SetBits(GPIOC, GPIO_Pin_13);

	USART1_Init();
	DHT11_Init();				/* waits 1.2 s so the DHT11 settles */

	Serial_Print("\r\n\r\n===== STM32F103C8  OLED + DHT11 (auto I2C) =====\r\n");
	Serial_Print("SYSCLK = ");
	Serial_PrintNum((uint32_t)(SystemCoreClock / 1000000u));
	Serial_Print(" MHz   USART1 = 115200 8N1\r\n");
	Serial_Print("DHT11: PA1   OLED: auto-detect on PB6/7 PB8/9 PB10/11 PB12/13\r\n");
	Serial_Print("--------------------------------------\r\n");

#if OLED_ENABLE
	oled_ok = OLED_AutoDetect();

	if (oled_ok)
	{
		OLED_ShowString(1, 1, "STM32 OLED+DHT11");
		OLED_ShowString(3, 1, "DHT11: PA1");
		Delay_ms(1000);
	}
#else
	oled_ok = 0;
	Serial_Print("[OLED] disabled (OLED_ENABLE=0) - sensor + serial only\r\n");
#endif

	while (1)
	{
		ok = DHT11_Read();
		cnt++;

		/* ---------- UART report ---------- */
		Serial_PutChar('#');
		Serial_PrintNum(cnt);
		Serial_Print("  raw = ");
		for (i = 0; i < 5; i++)
		{
			Serial_PrintHex2(DHT11_Raw[i]);
			Serial_PutChar(' ');
		}
		if (ok)
		{
			Serial_Print(" ->  T=");
			Serial_PrintNum(DHT11_Raw[2]);
			Serial_PutChar('.');
			Serial_PrintNum(DHT11_Raw[3]);
			Serial_Print("C  H=");
			Serial_PrintNum(DHT11_Raw[0]);
			Serial_PutChar('.');
			Serial_PrintNum(DHT11_Raw[1]);
			Serial_Print("%   OK\r\n");
		}
		else
		{
			Serial_Print(" ->  FAIL at stage ");
			Serial_PrintNum(DHT11_Stage);
			Serial_Print("\r\n");
		}

		/* ---------- OLED ---------- */
		if (oled_ok)
		{
			if (ok)
			{
				OLED_ShowString(1, 1, "TEMP ");
				OLED_ShowNum(1, 6, DHT11_Raw[2], 2);
				OLED_ShowChar(1, 8, '.');
				OLED_ShowNum(1, 9, DHT11_Raw[3], 2);
				OLED_ShowString(1, 12, "C");

				OLED_ShowString(2, 1, "HUMI ");
				OLED_ShowNum(2, 6, DHT11_Raw[0], 2);
				OLED_ShowChar(2, 8, '.');
				OLED_ShowNum(2, 9, DHT11_Raw[1], 2);
				OLED_ShowString(2, 12, "%");

				OLED_ShowString(4, 1, "STATUS OK   ");
			}
			else
			{
				OLED_ShowString(1, 1, "TEMP --.- C ");
				OLED_ShowString(2, 1, "HUMI --.- % ");

				OLED_ShowString(4, 1, "FAIL S");
				OLED_ShowNum(4, 7, DHT11_Stage, 1);
				if (DHT11_Stage >= 1 && DHT11_Stage <= 3)
					OLED_ShowString(4, 9, " NOREPLY ");
				else if (DHT11_Stage == 4)
					OLED_ShowString(4, 9, " TIMEOUT ");
				else
					OLED_ShowString(4, 9, " CHECKSUM");
			}

			OLED_ShowString(3, 1, "RAW ");
			OLED_ShowHexNum(3, 5, DHT11_Raw[0], 2);
			OLED_ShowChar(3, 7, ' ');
			OLED_ShowHexNum(3, 8, DHT11_Raw[1], 2);
			OLED_ShowChar(3, 10, ' ');
			OLED_ShowHexNum(3, 11, DHT11_Raw[2], 2);
			OLED_ShowChar(3, 13, ' ');
			OLED_ShowHexNum(3, 14, DHT11_Raw[3], 2);
		}

		/* ---------- LED ---------- */
		if (ok) GPIO_ResetBits(GPIOC, GPIO_Pin_13);
		else    GPIO_SetBits(GPIOC, GPIO_Pin_13);

		Delay_ms(2000);
	}
}
