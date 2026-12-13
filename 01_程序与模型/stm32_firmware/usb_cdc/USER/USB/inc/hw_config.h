/* hw_config.h —— 硬件相关初始化 */
#ifndef __HW_CONFIG_H
#define __HW_CONFIG_H

#include "stm32f10x.h"

void Set_System(void);              /* 时钟 / GPIO / 中断优先级 */
void Set_USBClock(void);            /* USB 48MHz 时钟 */
void USB_Interrupts_Config(void);   /* USB 中断向量 */
void USB_Cable_Config(FunctionalState NewState);  /* 蓝板板载上拉，空实现 */
void Delay_ms(uint32_t ms);
void LED_Init(void);
void LED_Toggle(void);

#endif /* __HW_CONFIG_H */
