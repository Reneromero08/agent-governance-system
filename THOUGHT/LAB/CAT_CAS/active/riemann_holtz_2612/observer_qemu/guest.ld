ENTRY(_start)
SECTIONS {
 . = 0x100000;
 .text : { KEEP(*(.multiboot)) *(.text*) }
 .rodata : { *(.rodata*) }
 . = ALIGN(4096);
 .data : { *(.data*) }
 .bss : { *(.bss*) *(COMMON) }
}
