/* usb_desc.c —— CDC（虚拟串口 / Virtual COM Port）描述符
 *
 * VID:PID = 0483:5740 —— ST 官方的 Virtual COM Port 标识，
 * Windows 和 Linux 都自带识别，香橙派上会出现 /dev/ttyACM0。
 */
#include "usb_lib.h"
#include "usb_desc.h"

/* ---------------- 设备描述符 ---------------- */
const uint8_t Virtual_Com_Port_DeviceDescriptor[VIRTUAL_COM_PORT_SIZ_DEVICE_DESC] =
{
  0x12,                        /* bLength              = 18 */
  0x01,                        /* bDescriptorType      = DEVICE_DESCRIPTOR */
  0x00, 0x02,                  /* bcdUSB               = 2.00 */
  0x02,                        /* bDeviceClass         = 0x02 (CDC) */
  0x00,                        /* bDeviceSubClass      = 0 */
  0x00,                        /* bDeviceProtocol      = 0 */
  0x40,                        /* bMaxPacketSize0      = 64 */
  0x83, 0x04,                  /* idVendor             = 0x0483 (ST) */
  0x40, 0x57,                  /* idProduct            = 0x5740 (Virtual COM Port) */
  0x00, 0x02,                  /* bcdDevice            = 2.00 */
  0x01,                        /* iManufacturer        = 1 */
  0x02,                        /* iProduct             = 2 */
  0x03,                        /* iSerialNumber        = 3 */
  0x01                         /* bNumConfigurations   = 1 */
};

/* ---------------- 配置描述符（含 CDC 类专用描述符） ----------------
 * 总长 67 字节：
 *   9  配置
 *   9  接口0（CDC 通信接口）
 *   5  Header Functional
 *   5  Call Management
 *   4  ACM
 *   5  Union
 *   7  EP2 IN（中断通知）
 *   9  接口1（CDC 数据接口）
 *   7  EP3 OUT（批量输出，主机->设备）
 *   7  EP1 IN （批量输入，设备->主机）
 * = 67
 */
const uint8_t Virtual_Com_Port_ConfigDescriptor[VIRTUAL_COM_PORT_SIZ_CONFIG_DESC] =
{
  /* ---------- 配置描述符 ---------- */
  0x09, 0x02, 0x43, 0x00, 0x02, 0x01, 0x00, 0x80, 0x32,
  /* 9, CONFIGURATION, wTotalLength=0x0043(67), bNumInterfaces=2,
     bConfigurationValue=1, iConfiguration=0, bmAttributes=0x80(总线供电),
     bMaxPower=0x32(100mA) */

  /* ---------- 接口 0：CDC 通信接口 ---------- */
  0x09, 0x04, 0x00, 0x00, 0x01, 0x02, 0x02, 0x01, 0x00,
  /* 9, INTERFACE, bInterfaceNumber=0, bAlternateSetting=0, bNumEndpoints=1,
     bInterfaceClass=0x02(CDC), bInterfaceSubClass=0x02(ACM),
     bInterfaceProtocol=0x01(AT 命令), iInterface=0 */

  /* Header Functional Descriptor */
  0x05, 0x24, 0x00, 0x10, 0x01,      /* bcdCDC = 0x0110 */

  /* Call Management Functional Descriptor */
  0x05, 0x24, 0x01, 0x00, 0x01,      /* 自己不管理呼叫，用数据接口 1 */

  /* ACM Functional Descriptor */
  0x04, 0x24, 0x02, 0x02,            /* 支持 Set/Get_Line_Coding */

  /* Union Functional Descriptor */
  0x05, 0x24, 0x06, 0x00, 0x01,      /* 通信接口 0 与数据接口 1 绑定 */

  /* ---------- EP2 IN：中断通知 ---------- */
  0x07, 0x05, 0x82, 0x03, 0x08, 0x00, 0xFF,
  /* 7, ENDPOINT, bEndpointAddress=0x82(EP2 IN), bmAttributes=0x03(中断),
     wMaxPacketSize=8, bInterval=0xFF */

  /* ---------- 接口 1：CDC 数据接口 ---------- */
  0x09, 0x04, 0x01, 0x00, 0x02, 0x0A, 0x00, 0x00, 0x00,
  /* 9, INTERFACE, bInterfaceNumber=1, bNumEndpoints=2,
     bInterfaceClass=0x0A(CDC Data) */

  /* ---------- EP3 OUT：批量输出（主机 -> 设备） ---------- */
  0x07, 0x05, 0x03, 0x02, 0x40, 0x00, 0x00,

  /* ---------- EP1 IN：批量输入（设备 -> 主机） ---------- */
  0x07, 0x05, 0x81, 0x02, 0x40, 0x00, 0x00
};

/* ---------------- 字符串描述符 ---------------- */

/* 语言 ID：0x0409 = 美式英语 */
const uint8_t Virtual_Com_Port_StringLangID[VIRTUAL_COM_PORT_SIZ_STRING_LANGID] =
{
  VIRTUAL_COM_PORT_SIZ_STRING_LANGID,
  0x03, /* bDescriptorType = STRING_DESCRIPTOR */
  0x09, 0x04
};

/* 厂商："STMicroelectronics" */
const uint8_t Virtual_Com_Port_StringVendor[VIRTUAL_COM_PORT_SIZ_STRING_VENDOR] =
{
  VIRTUAL_COM_PORT_SIZ_STRING_VENDOR,
  0x03, /* bDescriptorType = STRING_DESCRIPTOR */
  'S', 0, 'T', 0, 'M', 0, 'i', 0, 'c', 0, 'r', 0, 'o', 0, 'e', 0, 'l', 0,
  'e', 0, 'c', 0, 't', 0, 'r', 0, 'o', 0, 'n', 0, 'i', 0, 'c', 0, 's', 0
};

/* 产品名："STM32 Virtual COM Port" */
const uint8_t Virtual_Com_Port_StringProduct[VIRTUAL_COM_PORT_SIZ_STRING_PRODUCT] =
{
  VIRTUAL_COM_PORT_SIZ_STRING_PRODUCT,
  0x03, /* bDescriptorType = STRING_DESCRIPTOR */
  'S', 0, 'T', 0, 'M', 0, '3', 0, '2', 0, ' ', 0, 'V', 0, 'i', 0, 'r', 0,
  't', 0, 'u', 0, 'a', 0, 'l', 0, ' ', 0, 'C', 0, 'O', 0, 'M', 0, ' ', 0,
  'P', 0, 'o', 0, 'r', 0, 't', 0
};

/* 序列号："STM32VCP0001" */
const uint8_t Virtual_Com_Port_StringSerial[VIRTUAL_COM_PORT_SIZ_STRING_SERIAL] =
{
  VIRTUAL_COM_PORT_SIZ_STRING_SERIAL,
  0x03, /* bDescriptorType = STRING_DESCRIPTOR */
  'S', 0, 'T', 0, 'M', 0, '3', 0, '2', 0, 'V', 0, 'C', 0, 'P', 0,
  '0', 0, '0', 0, '0', 0, '1', 0
};
