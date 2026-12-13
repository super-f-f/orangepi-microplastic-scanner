/* usb_prop.h —— CDC 虚拟串口类处理函数声明 */
#ifndef __USB_PROP_H
#define __USB_PROP_H

#include "usb_core.h"

/* ---- CDC 类请求 (bRequest) ---- */
#define SEND_ENCAPSULATED_COMMAND   0x00
#define GET_ENCAPSULATED_RESPONSE   0x01
#define SET_COMM_FEATURE            0x02
#define GET_COMM_FEATURE            0x03
#define CLEAR_COMM_FEATURE          0x04
#define SET_LINE_CODING             0x20
#define GET_LINE_CODING             0x21
#define SET_CONTROL_LINE_STATE      0x22
#define SEND_BREAK                  0x23

/* ---- 本项目用到的端点「编号」（0-7），不是描述符里的 0x8x 地址 ---- */
#define EP_DATA_IN      1   /* EP1 IN  ：批量输入，设备 -> 主机 */
#define EP_CMD_IN       2   /* EP2 IN  ：中断输入，CDC 通知 */
#define EP_DATA_OUT     3   /* EP3 OUT ：批量输出，主机 -> 设备 */

/* ---- 设备属性回调 ---- */
void Virtual_Com_Port_init(void);
void Virtual_Com_Port_Reset(void);
void Virtual_Com_Port_Status_In(void);
void Virtual_Com_Port_Status_Out(void);
RESULT Virtual_Com_Port_Data_Setup(uint8_t RequestNo);
RESULT Virtual_Com_Port_NoData_Setup(uint8_t RequestNo);
RESULT Virtual_Com_Port_Get_Interface_Setting(uint8_t Interface, uint8_t AlternateSetting);
uint8_t *Virtual_Com_Port_GetDeviceDescriptor(uint16_t Length);
uint8_t *Virtual_Com_Port_GetConfigDescriptor(uint16_t Length);
uint8_t *Virtual_Com_Port_GetStringDescriptor(uint16_t Length);

/* ---- 标准请求回调 ---- */
void Virtual_Com_Port_GetConfiguration(void);
void Virtual_Com_Port_SetConfiguration(void);
void Virtual_Com_Port_GetInterface(void);
void Virtual_Com_Port_SetInterface(void);
void Virtual_Com_Port_GetStatus(void);
void Virtual_Com_Port_ClearFeature(void);
void Virtual_Com_Port_SetEndPointFeature(void);
void Virtual_Com_Port_SetDeviceFeature(void);
void Virtual_Com_Port_SetDeviceAddress(void);

/* ---- 真实端点回调（在 usb_endp.c 中实现）---- */
void EP1_IN_Callback(void);
void EP3_OUT_Callback(void);

#endif /* __USB_PROP_H */
