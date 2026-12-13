import sys
from intelhex import IntelHex
from pyocd.core.helpers import ConnectHelper

HEX = (sys.argv[1] if len(sys.argv) > 1
       else 'C:/Desktop/gongke/orangepi_2026_0803/01_程序与模型/stm32_firmware/oled_dht11_keil/Objects/Project.hex')

h = IntelHex()
h.loadhex(HEX)
start, end = h.minaddr(), h.maxaddr() + 1

session = ConnectHelper.session_with_chosen_probe(
    target_override="stm32f103rc",
    options={"frequency": 1000000},
)
with session:
    target = session.target
    data = target.read_memory_block8(start, end - start)

mismatch = 0
first_bad = None
for i, addr in enumerate(range(start, end)):
    if data[i] != h[addr]:
        mismatch += 1
        if first_bad is None:
            first_bad = addr

print("image range : 0x%08X - 0x%08X (%d bytes)" % (start, end - 1, end - start))
print("mismatched  : %d bytes" % mismatch)
if first_bad is not None:
    print("first bad   : 0x%08X" % first_bad)
    print(" flash 0x%08X = 0x%02X, expected 0x%02X" % (first_bad, data[first_bad - start], h[first_bad]))
