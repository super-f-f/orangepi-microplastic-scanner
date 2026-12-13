/* usb_prop.c —— CDC（虚拟串口）类处理
 *
 * 端点：EP1 BULK IN（设备->主机） / EP2 INT IN（通知） / EP3 BULK OUT（主机->设备）
 */
#include "usb_lib.h"
#include "usb_conf.h"
#include "usb_prop.h"
#include "usb_desc.h"
#include "usb_pwr.h"
#include "hw_config.h"

/* 行编码：115200 bps, 1 停止位, 无校验, 8 数据位
 * 字节序：dwDTERate(4) bCharFormat(1) bParityType(1) bDataBits(1)
 * 0x0001C200 = 115200
 */
uint8_t LineCoding[7] = { 0x00, 0xC2, 0x01, 0x00, 0x00, 0x00, 0x08 };

/* -------------------------------------------------------------------------- */
/* 结构与描述符表                                                              */
/* -------------------------------------------------------------------------- */

DEVICE Device_Table =
{
  EP_NUM,      /* 用到的端点数 */
  1            /* 配置数 */
};

DEVICE_PROP Device_Property =
{
  Virtual_Com_Port_init,
  Virtual_Com_Port_Reset,
  Virtual_Com_Port_Status_In,
  Virtual_Com_Port_Status_Out,
  Virtual_Com_Port_Data_Setup,
  Virtual_Com_Port_NoData_Setup,
  Virtual_Com_Port_Get_Interface_Setting,
  Virtual_Com_Port_GetDeviceDescriptor,
  Virtual_Com_Port_GetConfigDescriptor,
  Virtual_Com_Port_GetStringDescriptor,
  0,
  0x40                     /* MAX PACKET SIZE = 64 */
};

USER_STANDARD_REQUESTS User_Standard_Requests =
{
  Virtual_Com_Port_GetConfiguration,
  Virtual_Com_Port_SetConfiguration,
  Virtual_Com_Port_GetInterface,
  Virtual_Com_Port_SetInterface,
  Virtual_Com_Port_GetStatus,
  Virtual_Com_Port_ClearFeature,
  Virtual_Com_Port_SetEndPointFeature,
  Virtual_Com_Port_SetDeviceFeature,
  Virtual_Com_Port_SetDeviceAddress
};

ONE_DESCRIPTOR Device_Descriptor =
{
  (uint8_t*)Virtual_Com_Port_DeviceDescriptor,
  VIRTUAL_COM_PORT_SIZ_DEVICE_DESC
};

ONE_DESCRIPTOR Config_Descriptor =
{
  (uint8_t*)Virtual_Com_Port_ConfigDescriptor,
  VIRTUAL_COM_PORT_SIZ_CONFIG_DESC
};

ONE_DESCRIPTOR String_Descriptor[4] =
{
  {(uint8_t*)Virtual_Com_Port_StringLangID,  VIRTUAL_COM_PORT_SIZ_STRING_LANGID},
  {(uint8_t*)Virtual_Com_Port_StringVendor,  VIRTUAL_COM_PORT_SIZ_STRING_VENDOR},
  {(uint8_t*)Virtual_Com_Port_StringProduct, VIRTUAL_COM_PORT_SIZ_STRING_PRODUCT},
  {(uint8_t*)Virtual_Com_Port_StringSerial,  VIRTUAL_COM_PORT_SIZ_STRING_SERIAL}
};

/* -------------------------------------------------------------------------- */
/* 私有函数原型                                                                */
/* -------------------------------------------------------------------------- */
static uint8_t *Virtual_Com_Port_GetLineCoding(uint16_t Length);
static uint8_t *Virtual_Com_Port_SetLineCoding(uint16_t Length);

/*******************************************************************************
* 名称 : Virtual_Com_Port_init
*******************************************************************************/
void Virtual_Com_Port_init(void)
{
  pInformation->Current_Configuration = 0;

  /* 上电并连接 USB */
  PowerOn();

  /* 基本设备初始化 */
  USB_SIL_Init();

  bDeviceState = UNCONNECTED;
}

/*******************************************************************************
* 名称 : Virtual_Com_Port_Reset
* 功能 : 总线复位 / 枚举开始时配置所有端点
*******************************************************************************/
void Virtual_Com_Port_Reset(void)
{
  pInformation->Current_Configuration = 0;
  pInformation->Current_Interface = 0;
  pInformation->Current_Feature = Virtual_Com_Port_ConfigDescriptor[7];

  SetBTABLE(BTABLE_ADDRESS);

  /* ---- EP0 控制端点 ---- */
  SetEPType(ENDP0, EP_CONTROL);
  SetEPTxStatus(ENDP0, EP_TX_STALL);
  SetEPRxAddr(ENDP0, ENDP0_RXADDR);
  SetEPTxAddr(ENDP0, ENDP0_TXADDR);
  Clear_Status_Out(ENDP0);
  SetEPRxCount(ENDP0, Device_Property.MaxPacketSize);
  SetEPRxValid(ENDP0);

  /* ---- EP1 BULK IN（设备 -> 主机）---- */
  SetEPType(ENDP1, EP_BULK);
  SetEPTxAddr(ENDP1, ENDP1_TXADDR);
  SetEPTxStatus(ENDP1, EP_TX_NAK);
  SetEPRxStatus(ENDP1, EP_RX_DIS);

  /* ---- EP2 INT IN（CDC 通知）---- */
  SetEPType(ENDP2, EP_INTERRUPT);
  SetEPTxAddr(ENDP2, ENDP2_TXADDR);
  SetEPRxStatus(ENDP2, EP_RX_DIS);
  SetEPTxStatus(ENDP2, EP_TX_NAK);

  /* ---- EP3 BULK OUT（主机 -> 设备）---- */
  SetEPType(ENDP3, EP_BULK);
  SetEPRxAddr(ENDP3, ENDP3_RXADDR);
  SetEPRxCount(ENDP3, VIRTUAL_COM_PORT_DATA_SIZE);
  SetEPRxStatus(ENDP3, EP_RX_VALID);
  SetEPTxStatus(ENDP3, EP_TX_DIS);

  SetDeviceAddress(0);

  bDeviceState = ATTACHED;
}

/*******************************************************************************
* 名称 : Virtual_Com_Port_SetConfiguration
*******************************************************************************/
void Virtual_Com_Port_SetConfiguration(void)
{
  DEVICE_INFO *pInfo = &Device_Info;

  if (pInfo->Current_Configuration != 0)
  {
    bDeviceState = CONFIGURED;
  }
}

/*******************************************************************************
* 名称 : Virtual_Com_Port_SetDeviceAddress
*******************************************************************************/
void Virtual_Com_Port_SetDeviceAddress(void)
{
  bDeviceState = ADDRESSED;
}

/* 下面几个标准请求 USB 库自己已经处理好了，回调留空即可 */
void Virtual_Com_Port_GetConfiguration(void)  {}
void Virtual_Com_Port_GetInterface(void)      {}
void Virtual_Com_Port_SetInterface(void)      {}
void Virtual_Com_Port_GetStatus(void)         {}
void Virtual_Com_Port_ClearFeature(void)      {}
void Virtual_Com_Port_SetEndPointFeature(void){}
void Virtual_Com_Port_SetDeviceFeature(void)  {}

/*******************************************************************************
* 名称 : Virtual_Com_Port_Status_In / Out
*******************************************************************************/
void Virtual_Com_Port_Status_In(void)
{
  /* SET_LINE_CODING 完成后会走到这里；本项目不需要做别的 */
}

void Virtual_Com_Port_Status_Out(void)
{
}

/*******************************************************************************
* 名称 : Virtual_Com_Port_Data_Setup
* 功能 : 处理"带数据阶段"的类请求
*******************************************************************************/
RESULT Virtual_Com_Port_Data_Setup(uint8_t RequestNo)
{
  uint8_t *(*CopyRoutine)(uint16_t);

  CopyRoutine = NULL;

  if (Type_Recipient == (CLASS_REQUEST | INTERFACE_RECIPIENT))
  {
    if (RequestNo == GET_LINE_CODING)
    {
      CopyRoutine = Virtual_Com_Port_GetLineCoding;
    }
    else if (RequestNo == SET_LINE_CODING)
    {
      CopyRoutine = Virtual_Com_Port_SetLineCoding;
    }
  }

  if (CopyRoutine == NULL)
  {
    return USB_UNSUPPORT;
  }

  pInformation->Ctrl_Info.CopyData = CopyRoutine;
  pInformation->Ctrl_Info.Usb_wOffset = 0;
  (*CopyRoutine)(0);
  return USB_SUCCESS;
}

/*******************************************************************************
* 名称 : Virtual_Com_Port_NoData_Setup
* 功能 : 处理"不带数据阶段"的类请求
*******************************************************************************/
RESULT Virtual_Com_Port_NoData_Setup(uint8_t RequestNo)
{
  if (Type_Recipient == (CLASS_REQUEST | INTERFACE_RECIPIENT))
  {
    if ((RequestNo == SET_COMM_FEATURE) ||
        (RequestNo == SET_CONTROL_LINE_STATE) ||
        (RequestNo == SEND_ENCAPSULATED_COMMAND) ||
        (RequestNo == SEND_BREAK))
    {
      return USB_SUCCESS;
    }
  }

  return USB_UNSUPPORT;
}

/*******************************************************************************
* 名称 : Virtual_Com_Port_Get_Interface_Setting
*******************************************************************************/
RESULT Virtual_Com_Port_Get_Interface_Setting(uint8_t Interface, uint8_t AlternateSetting)
{
  if (AlternateSetting > 0)
  {
    return USB_UNSUPPORT;
  }
  if (Interface > 1)          /* 本设备有 0(通信) 和 1(数据) 两个接口 */
  {
    return USB_UNSUPPORT;
  }
  return USB_SUCCESS;
}

/*******************************************************************************
* 名称 : 描述符获取
*******************************************************************************/
uint8_t *Virtual_Com_Port_GetDeviceDescriptor(uint16_t Length)
{
  return Standard_GetDescriptorData(Length, &Device_Descriptor);
}

uint8_t *Virtual_Com_Port_GetConfigDescriptor(uint16_t Length)
{
  return Standard_GetDescriptorData(Length, &Config_Descriptor);
}

uint8_t *Virtual_Com_Port_GetStringDescriptor(uint16_t Length)
{
  uint8_t wValue0 = pInformation->USBwValue0;

  if (wValue0 > 3)
  {
    return NULL;
  }
  return Standard_GetDescriptorData(Length, &String_Descriptor[wValue0]);
}

/*******************************************************************************
* 名称 : Virtual_Com_Port_GetLineCoding  （主机读走行编码）
*******************************************************************************/
static uint8_t *Virtual_Com_Port_GetLineCoding(uint16_t Length)
{
  if (Length == 0)
  {
    pInformation->Ctrl_Info.Usb_wLength = 7;
    return NULL;
  }
  return LineCoding;
}

/*******************************************************************************
* 名称 : Virtual_Com_Port_SetLineCoding  （主机下发行编码，库会拷进 LineCoding）
*******************************************************************************/
static uint8_t *Virtual_Com_Port_SetLineCoding(uint16_t Length)
{
  if (Length == 0)
  {
    pInformation->Ctrl_Info.Usb_wLength = 7;
    return LineCoding;
  }
  return LineCoding;
}
