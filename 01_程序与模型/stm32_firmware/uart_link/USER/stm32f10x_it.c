/* stm32f10x_it.c —— 只保留异常处理；USART1 中断放在 main.c 里
 * （原来的版本是厂商测试程序的，这里精简掉，避免重复定义 USART1_IRQHandler）
 */
#include "stm32f10x_it.h"

void NMI_Handler(void)        {}
void HardFault_Handler(void)  { while (1) {} }
void MemManage_Handler(void)  { while (1) {} }
void BusFault_Handler(void)   { while (1) {} }
void UsageFault_Handler(void) { while (1) {} }
void SVC_Handler(void)        {}
void DebugMon_Handler(void)   {}
void PendSV_Handler(void)     {}
void SysTick_Handler(void)    {}
