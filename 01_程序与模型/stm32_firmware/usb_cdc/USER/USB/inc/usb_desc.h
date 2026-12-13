/* usb_desc.h —— CDC 虚拟串口描述符声明 */
#ifndef __USB_DESC_H
#define __USB_DESC_H

/* 端点包大小 */
#define VIRTUAL_COM_PORT_DATA_SIZE              64   /* EP1 IN / EP3 OUT */
#define VIRTUAL_COM_PORT_INT_SIZE               8    /* EP2 IN 通知 */

/* 各描述符长度（字节），必须和 usb_desc.c 里的数组严格一致 */
#define VIRTUAL_COM_PORT_SIZ_DEVICE_DESC        18
#define VIRTUAL_COM_PORT_SIZ_CONFIG_DESC        67
#define VIRTUAL_COM_PORT_SIZ_STRING_LANGID      4
#define VIRTUAL_COM_PORT_SIZ_STRING_VENDOR      38   /* "STMicroelectronics"     18 字符 */
#define VIRTUAL_COM_PORT_SIZ_STRING_PRODUCT     46   /* "STM32 Virtual COM Port" 22 字符 */
#define VIRTUAL_COM_PORT_SIZ_STRING_SERIAL      26   /* "STM32VCP0001"           12 字符 */

extern const uint8_t Virtual_Com_Port_DeviceDescriptor[VIRTUAL_COM_PORT_SIZ_DEVICE_DESC];
extern const uint8_t Virtual_Com_Port_ConfigDescriptor[VIRTUAL_COM_PORT_SIZ_CONFIG_DESC];

extern const uint8_t Virtual_Com_Port_StringLangID[VIRTUAL_COM_PORT_SIZ_STRING_LANGID];
extern const uint8_t Virtual_Com_Port_StringVendor[VIRTUAL_COM_PORT_SIZ_STRING_VENDOR];
extern const uint8_t Virtual_Com_Port_StringProduct[VIRTUAL_COM_PORT_SIZ_STRING_PRODUCT];
extern const uint8_t Virtual_Com_Port_StringSerial[VIRTUAL_COM_PORT_SIZ_STRING_SERIAL];

#endif /* __USB_DESC_H */
