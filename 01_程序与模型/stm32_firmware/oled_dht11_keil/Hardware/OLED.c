#include "stm32f10x.h"
#include "OLED_Font.h"
#include "Delay.h"

/* Pin config is switchable at runtime so the firmware can auto-detect
 * which pin pair the OLED is really wired to.
 * Default: PB6 = SCL, PB7 = SDA   (the tutorial uses PB8 = SCL, PB9 = SDA) */
static uint16_t g_scl  = GPIO_Pin_6;
static uint16_t g_sda  = GPIO_Pin_7;
static uint8_t  g_addr = 0x78;          /* 8-bit write address (0x3C << 1) */

#define OLED_W_SCL(x)   GPIO_WriteBit(GPIOB, g_scl, (BitAction)(x))
#define OLED_W_SDA(x)   GPIO_WriteBit(GPIOB, g_sda, (BitAction)(x))

/* Select the slave address used by OLED_WriteCommand / OLED_WriteData */
void OLED_SetAddr(uint8_t addr8)
{
	g_addr = addr8;
}

/* NACK counter: how many bytes the display refused during writes */
static uint16_t g_nack = 0;

uint16_t OLED_GetNackCount(void)
{
	return g_nack;
}

void OLED_ResetNackCount(void)
{
	g_nack = 0;
}

/* I2C bit period. The tutorial code toggles the pins as fast as the core can
 * (well over 1 MHz), which many SSD1306 clones and long dupont wires do not
 * tolerate: they ACK the address but corrupt the following bytes, so the panel
 * stays black. 5 us per edge keeps us a bit under 100 kHz. */
#define OLED_I2C_DELAY()   Delay_us(5)

/* Configure the two pins as open-drain outputs and release the bus */
void OLED_SetBus(uint16_t scl, uint16_t sda)
{
	GPIO_InitTypeDef GPIO_InitStructure;

	g_scl = scl;
	g_sda = sda;

	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOB, ENABLE);

	GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_Out_OD;
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
	GPIO_InitStructure.GPIO_Pin   = scl;
	GPIO_Init(GPIOB, &GPIO_InitStructure);
	GPIO_InitStructure.GPIO_Pin   = sda;
	GPIO_Init(GPIOB, &GPIO_InitStructure);

	OLED_W_SCL(1);
	OLED_W_SDA(1);
}

/* Pin initialisation (keeps the currently selected pins) */
void OLED_I2C_Init(void)
{
	OLED_SetBus(g_scl, g_sda);
}

/* SDA direction helpers: the ACK bit has to be read as a real input */
static void OLED_SDA_Output(void)
{
	GPIO_InitTypeDef s;
	s.GPIO_Mode  = GPIO_Mode_Out_OD;
	s.GPIO_Speed = GPIO_Speed_50MHz;
	s.GPIO_Pin   = g_sda;
	GPIO_Init(GPIOB, &s);
}

static void OLED_SDA_Input(void)
{
	GPIO_InitTypeDef s;
	s.GPIO_Mode  = GPIO_Mode_IN_FLOATING;
	s.GPIO_Speed = GPIO_Speed_50MHz;
	s.GPIO_Pin   = g_sda;
	GPIO_Init(GPIOB, &s);
}

/**
  * @brief  I2C start
  */
void OLED_I2C_Start(void)
{
	OLED_W_SDA(1);
	OLED_I2C_DELAY();
	OLED_W_SCL(1);
	OLED_I2C_DELAY();
	OLED_W_SDA(0);
	OLED_I2C_DELAY();
	OLED_W_SCL(0);
	OLED_I2C_DELAY();
}

/**
  * @brief  I2C stop
  */
void OLED_I2C_Stop(void)
{
	OLED_W_SDA(0);
	OLED_I2C_DELAY();
	OLED_W_SCL(1);
	OLED_I2C_DELAY();
	OLED_W_SDA(1);
	OLED_I2C_DELAY();
}

/**
  * @brief  Send one byte, return 1 if the slave ACKed it
  */
uint8_t OLED_I2C_SendByte(uint8_t Byte)
{
	uint8_t i;
	uint8_t ack;

	for (i = 0; i < 8; i++)
	{
		OLED_W_SDA(!!(Byte & (0x80 >> i)));
		OLED_I2C_DELAY();
		OLED_W_SCL(1);
		OLED_I2C_DELAY();
		OLED_W_SCL(0);
		OLED_I2C_DELAY();
	}

	OLED_W_SDA(1);			/* release SDA for the ACK bit */
	OLED_I2C_DELAY();
	OLED_W_SCL(1);
	OLED_I2C_DELAY();
	OLED_SDA_Input();
	OLED_I2C_DELAY();
	ack = (GPIO_ReadInputDataBit(GPIOB, g_sda) == 0) ? 1 : 0;
	OLED_SDA_Output();
	OLED_W_SCL(0);
	OLED_I2C_DELAY();

	return ack;
}

/**
  * @brief  Write one command to the OLED
  */
void OLED_WriteCommand(uint8_t Command)
{
	OLED_I2C_Start();
	if (!OLED_I2C_SendByte(g_addr)) g_nack++;
	if (!OLED_I2C_SendByte(0x00)) g_nack++;
	if (!OLED_I2C_SendByte(Command)) g_nack++;
	OLED_I2C_Stop();
}

/**
  * @brief  Write one data byte to the OLED
  */
void OLED_WriteData(uint8_t Data)
{
	OLED_I2C_Start();
	if (!OLED_I2C_SendByte(g_addr)) g_nack++;
	if (!OLED_I2C_SendByte(0x40)) g_nack++;
	if (!OLED_I2C_SendByte(Data)) g_nack++;
	OLED_I2C_Stop();
}

/**
  * @brief  Set cursor position
  * @param  Y row, 0..7
  * @param  X column, 0..127
  */
void OLED_SetCursor(uint8_t Y, uint8_t X)
{
	OLED_WriteCommand(0xB0 | Y);					//Y
	OLED_WriteCommand(0x10 | ((X & 0xF0) >> 4));	//X high nibble
	OLED_WriteCommand(0x00 | (X & 0x0F));			//X low nibble
}

/**
  * @brief  Fill the whole screen with one byte pattern (0xFF = all pixels on)
  */
void OLED_Fill(uint8_t Pattern)
{
	uint8_t i, j;
	for (j = 0; j < 8; j++)
	{
		OLED_SetCursor(j, 0);
		for (i = 0; i < 128; i++)
		{
			OLED_WriteData(Pattern);
		}
	}
}

/**
  * @brief  Clear the whole screen
  */
void OLED_Clear(void)
{
	OLED_Fill(0x00);
}

/**
  * @brief  Show one character
  */
void OLED_ShowChar(uint8_t Line, uint8_t Column, char Char)
{
	uint8_t i;
	OLED_SetCursor((Line - 1) * 2, (Column - 1) * 8);		//upper half
	for (i = 0; i < 8; i++)
	{
		OLED_WriteData(OLED_F8x16[Char - ' '][i]);
	}
	OLED_SetCursor((Line - 1) * 2 + 1, (Column - 1) * 8);	//lower half
	for (i = 0; i < 8; i++)
	{
		OLED_WriteData(OLED_F8x16[Char - ' '][i + 8]);
	}
}

/**
  * @brief  Show a string
  */
void OLED_ShowString(uint8_t Line, uint8_t Column, char *String)
{
	uint8_t i;
	for (i = 0; String[i] != '\0'; i++)
	{
		OLED_ShowChar(Line, Column + i, String[i]);
	}
}

/**
  * @brief  X^Y
  */
uint32_t OLED_Pow(uint32_t X, uint32_t Y)
{
	uint32_t Result = 1;
	while (Y--)
	{
		Result *= X;
	}
	return Result;
}

/**
  * @brief  Show an unsigned decimal number
  */
void OLED_ShowNum(uint8_t Line, uint8_t Column, uint32_t Number, uint8_t Length)
{
	uint8_t i;
	for (i = 0; i < Length; i++)
	{
		OLED_ShowChar(Line, Column + i, Number / OLED_Pow(10, Length - i - 1) % 10 + '0');
	}
}

/**
  * @brief  Show a signed decimal number
  */
void OLED_ShowSignedNum(uint8_t Line, uint8_t Column, int32_t Number, uint8_t Length)
{
	uint8_t i;
	uint32_t Number1;
	if (Number >= 0)
	{
		OLED_ShowChar(Line, Column, '+');
		Number1 = Number;
	}
	else
	{
		OLED_ShowChar(Line, Column, '-');
		Number1 = -Number;
	}
	for (i = 0; i < Length; i++)
	{
		OLED_ShowChar(Line, Column + i + 1, Number1 / OLED_Pow(10, Length - i - 1) % 10 + '0');
	}
}

/**
  * @brief  Show a hex number
  */
void OLED_ShowHexNum(uint8_t Line, uint8_t Column, uint32_t Number, uint8_t Length)
{
	uint8_t i, SingleNumber;
	for (i = 0; i < Length; i++)
	{
		SingleNumber = Number / OLED_Pow(16, Length - i - 1) % 16;
		if (SingleNumber < 10)
		{
			OLED_ShowChar(Line, Column + i, SingleNumber + '0');
		}
		else
		{
			OLED_ShowChar(Line, Column + i, SingleNumber - 10 + 'A');
		}
	}
}

/**
  * @brief  Show a binary number
  */
void OLED_ShowBinNum(uint8_t Line, uint8_t Column, uint32_t Number, uint8_t Length)
{
	uint8_t i;
	for (i = 0; i < Length; i++)
	{
		OLED_ShowChar(Line, Column + i, Number / OLED_Pow(2, Length - i - 1) % 2 + '0');
	}
}

/**
  * @brief  Read the idle level of both lines.
  *         scl=1 and sda=1 means the module is powered and its pull-ups work.
  */
void OLED_BusIdle(uint8_t *sclLevel, uint8_t *sdaLevel)
{
	uint16_t i;

	OLED_W_SCL(1);
	OLED_W_SDA(1);
	for (i = 0; i < 300; i++);              /* let the pull-ups do their job */

	*sclLevel = (uint8_t)GPIO_ReadInputDataBit(GPIOB, g_scl);
	*sdaLevel = (uint8_t)GPIO_ReadInputDataBit(GPIOB, g_sda);
}

/**
  * @brief  Send one 8-bit address and report whether the slave ACKed.
  * @retval 1 = ACK (pin pulled low by the slave), 0 = no ACK
  */
uint8_t OLED_ProbeAddr(uint8_t addr8)
{
	uint8_t  i;
	uint8_t  ack;
	GPIO_InitTypeDef GPIO_InitStructure;

	OLED_I2C_Start();
	for (i = 0; i < 8; i++)
	{
		OLED_W_SDA(!!(addr8 & (0x80 >> i)));
		OLED_W_SCL(1);
		OLED_W_SCL(0);
	}

	/* release SDA and let the weak pull-up win before sampling */
	OLED_W_SDA(1);
	OLED_W_SCL(1);
	Delay_us(20);

	/* read the ACK bit with SDA as a real input (more reliable than IDR
	   read-back in open-drain output mode) */
	GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_IN_FLOATING;
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
	GPIO_InitStructure.GPIO_Pin   = g_sda;
	GPIO_Init(GPIOB, &GPIO_InitStructure);
	Delay_us(5);
	ack = (GPIO_ReadInputDataBit(GPIOB, g_sda) == 0) ? 1 : 0;

	/* back to open-drain output for the STOP */
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_Out_OD;
	GPIO_Init(GPIOB, &GPIO_InitStructure);
	OLED_W_SDA(1);

	OLED_W_SCL(0);
	OLED_W_SDA(0);              /* STOP */
	OLED_W_SCL(1);
	OLED_W_SDA(1);

	return ack;
}

/**
  * @brief  OLED initialisation (SSD1306 command sequence)
  */
void OLED_Init(void)
{
	uint32_t i, j;

	for (i = 0; i < 1000; i++)			/* power-on delay */
	{
		for (j = 0; j < 1000; j++);
	}

	OLED_I2C_Init();			/* port initialisation */

	OLED_WriteCommand(0xAE);	//display off

	OLED_WriteCommand(0xD5);	//clock divide ratio / oscillator frequency
	OLED_WriteCommand(0x80);

	OLED_WriteCommand(0xA8);	//multiplex ratio
	OLED_WriteCommand(0x3F);

	OLED_WriteCommand(0xD3);	//display offset
	OLED_WriteCommand(0x00);

	OLED_WriteCommand(0x40);	//start line

	OLED_WriteCommand(0xA1);	//segment remap (0xA1 normal, 0xA0 mirrored)

	OLED_WriteCommand(0xC8);	//COM scan direction (0xC8 normal, 0xC0 flipped)

	OLED_WriteCommand(0xDA);	//COM pins hardware config
	OLED_WriteCommand(0x12);

	OLED_WriteCommand(0x81);	//contrast
	OLED_WriteCommand(0xCF);

	OLED_WriteCommand(0xD9);	//pre-charge period
	OLED_WriteCommand(0xF1);

	OLED_WriteCommand(0xDB);	//VCOMH deselect level
	OLED_WriteCommand(0x30);

	OLED_WriteCommand(0xA4);	//entire display on/off

	OLED_WriteCommand(0xA6);	//normal / inverted

	OLED_WriteCommand(0x8D);	//charge pump
	OLED_WriteCommand(0x14);

	OLED_WriteCommand(0xAF);	//display on

	OLED_Clear();				//clear screen
}
