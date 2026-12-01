; UEFI services for the network kernel. GRUB enters it in 64-bit mode with
; the boot services still running (Multiboot2 EFI tags), so the firmware keeps
; its page tables, interrupts and drivers; its network driver serves os/net.asm.
; Only the bootstrap processor calls the firmware, through efi_call, which
; follows the Microsoft x64 convention and preserves xmm0-xmm5 for our code.
extern efi_mode
section .text

; rax = function; rcx, rdx, r8, r9 = arguments 1-4; efi_arg5..7 = 5-7.
; Clobbers rax, rcx, rdx, r8-r11 like the firmware; rax = EFI status.
efi_call:
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,160
    movdqu [rsp+64],xmm0
    movdqu [rsp+80],xmm1
    movdqu [rsp+96],xmm2
    movdqu [rsp+112],xmm3
    movdqu [rsp+128],xmm4
    movdqu [rsp+144],xmm5
    mov r10,[efi_arg5]
    mov [rsp+32],r10
    mov r10,[efi_arg6]
    mov [rsp+40],r10
    mov r10,[efi_arg7]
    mov [rsp+48],r10
    call rax
    movdqu xmm0,[rsp+64]
    movdqu xmm1,[rsp+80]
    movdqu xmm2,[rsp+96]
    movdqu xmm3,[rsp+112]
    movdqu xmm4,[rsp+128]
    movdqu xmm5,[rsp+144]
    mov rsp,rbp
    pop rbp
    ret

; Boot-services function at offset %1.
%macro BS_CALL 1
    mov rax,[efi_bs]
    mov rax,[rax+%1]
    call efi_call
%endmacro

; Firmware tables, the watchdog and the TSC rate.
efi_init:
    mov rax,[efi_system_table]
    test rax,rax
    jz fail
    mov rcx,[rax+96]
    mov [efi_bs],rcx
    mov rcx,[rax+88]
    mov [efi_rt],rcx
    mov rcx,[rax+48]
    mov [efi_conin],rcx
    xor ecx,ecx
    xor edx,edx
    xor r8d,r8d
    xor r9d,r9d
    BS_CALL 256                     ; SetWatchdogTimer(0): no reset after 5 minutes
    rdtsc
    shl rdx,32
    or rax,rdx
    push rax
    mov ecx,50000
    BS_CALL 248                     ; Stall 50 ms
    rdtsc
    shl rdx,32
    or rax,rdx
    pop rcx
    sub rax,rcx
    xor edx,edx
    mov ecx,50
    div rcx
    mov [tsc_per_ms],rax
    ret

; rsi = bytes. Zeroed pages below 4 GiB owned by us, or -12.
efi_allocate:
    push rbx
    lea rbx,[rsi+4095]
    shr rbx,12
    mov eax,0xffffffff
    mov [efi_address],rax
    mov ecx,1                       ; AllocateMaxAddress
    mov edx,2                       ; EfiLoaderData
    mov r8,rbx
    mov r9d,efi_address
    BS_CALL 40
    test rax,rax
    jnz .error
    mov rdi,[efi_address]
    mov rcx,rbx
    shl rcx,9
    xor eax,eax
    rep stosq
    mov rax,[efi_address]
    pop rbx
    ret
.error:
    mov rax,-12
    pop rbx
    ret

; rax = one page below 1 MiB for the AP trampoline, or 0.
efi_low_page:
    mov qword [efi_address],0x9ffff
    mov ecx,1                       ; AllocateMaxAddress
    mov edx,1                       ; EfiLoaderCode
    mov r8d,1
    mov r9d,efi_address
    BS_CALL 40
    test rax,rax
    jnz .none
    mov rax,[efi_address]
    cmp rax,0x1000
    jb .none
    ret
.none:
    xor eax,eax
    ret

; Keyboard through the firmware (USB or PS/2): eax = byte or 0.
efi_keyboard_poll:
    mov rcx,[efi_conin]
    test rcx,rcx
    jz .none
    mov rax,[rcx+8]                 ; ReadKeyStroke
    mov edx,efi_key
    call efi_call
    test rax,rax
    jnz .none
    movzx eax,word [efi_key]
    cmp eax,0x17                    ; SCAN_ESC
    je .escape
    movzx edx,word [efi_key+2]
    test edx,edx
    jz .none
    cmp edx,0x80
    jae .unicode
    mov eax,edx
    ret
.unicode:
    call keyboard_queue
    jmp keyboard_poll
.escape:
    mov eax,27
    ret
.none:
    xor eax,eax
    ret

; rax = seconds since 1970 from the firmware clock (local time treated as UTC).
unix_time:
    mov rax,[efi_rt]
    test rax,rax
    jz .none
    mov rcx,efi_time
    xor edx,edx
    mov rax,[rax+24]                ; GetTime
    call efi_call
    test rax,rax
    jnz .none
    ; Days from 1970-01-01 (Howard Hinnant's days_from_civil).
    movzx eax,word [efi_time]
    movzx ecx,byte [efi_time+2]     ; month
    movzx edx,byte [efi_time+3]     ; day
    cmp ecx,2
    ja .march
    dec eax                         ; January and February count with the previous year
.march:
    push rdx
    mov r8d,eax                     ; y
    xor edx,edx
    mov r9d,400
    div r9d                         ; eax = era, edx = year of era
    mov r10d,eax
    mov r11d,edx
    pop rdx
    lea eax,[rcx+9]                 ; (month + 9) % 12
    cmp eax,12
    jb .mp
    sub eax,12
.mp:
    imul eax,eax,153
    add eax,2
    push rdx
    xor edx,edx
    mov ecx,5
    div ecx
    pop rdx
    lea eax,[rax+rdx-1]             ; day of year
    imul ecx,r11d,365
    add ecx,eax
    mov eax,r11d
    shr eax,2
    add ecx,eax
    mov eax,r11d
    push rdx
    xor edx,edx
    mov r9d,100
    div r9d
    pop rdx
    sub ecx,eax                     ; day of era
    imul rax,r10,146097
    add rax,rcx
    sub rax,719468
    imul rax,rax,86400
    movzx ecx,byte [efi_time+4]
    imul ecx,ecx,3600
    add rax,rcx
    movzx ecx,byte [efi_time+5]
    imul ecx,ecx,60
    add rax,rcx
    movzx ecx,byte [efi_time+6]
    add rax,rcx
    ret
.none:
    xor eax,eax
    ret

section .bss
alignb 8
efi_system_table: resq 1
efi_image_handle: resq 1
efi_bs: resq 1
efi_rt: resq 1
efi_conin: resq 1
efi_arg5: resq 1
efi_arg6: resq 1
efi_arg7: resq 1
efi_address: resq 1
efi_time: resb 16
efi_key: resd 1
section .text
