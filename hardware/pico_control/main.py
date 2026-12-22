from machine import Pin

# Also establish OFF if importing the application fails.
Pin(0, Pin.OUT, value=0)

from switch_controller import main

main()
