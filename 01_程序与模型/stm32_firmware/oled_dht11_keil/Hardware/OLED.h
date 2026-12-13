#ifndef __OLED_H
#define __OLED_H

void OLED_Init(void);
void OLED_Clear(void);
void OLED_ShowChar(uint8_t Line, uint8_t Column, char Char);
void OLED_ShowString(uint8_t Line, uint8_t Column, char *String);
void OLED_ShowNum(uint8_t Line, uint8_t Column, uint32_t Number, uint8_t Length);
void OLED_ShowSignedNum(uint8_t Line, uint8_t Column, int32_t Number, uint8_t Length);
void OLED_ShowHexNum(uint8_t Line, uint8_t Column, uint32_t Number, uint8_t Length);
void OLED_ShowBinNum(uint8_t Line, uint8_t Column, uint32_t Number, uint8_t Length);

/* auto-detect helpers */
void    OLED_SetBus(uint16_t scl, uint16_t sda);
void    OLED_SetAddr(uint8_t addr8);
void    OLED_BusIdle(uint8_t *sclLevel, uint8_t *sdaLevel);
uint8_t OLED_ProbeAddr(uint8_t addr8);

/* test / diagnostics */
void     OLED_Fill(uint8_t Pattern);
void     OLED_WriteCommand(uint8_t Command);
void     OLED_WriteData(uint8_t Data);
uint16_t OLED_GetNackCount(void);
void     OLED_ResetNackCount(void);

#endif
