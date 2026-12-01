; IPv4 over the UEFI firmware's Ethernet driver (Simple Network Protocol):
; DHCP or a static address, ARP replies, ping, and one TCP connection at a
; time for server.asm. Polled by the bootstrap processor only.
%define SNP_START 8
%define SNP_INITIALIZE 24
%define SNP_FILTERS 48
%define SNP_STATUS 88
%define SNP_TRANSMIT 96
%define SNP_RECEIVE 104
%define SNP_MODE 120
%define RX_SIZE 65536               ; TCP receive ring
%define TX_SIZE 65536               ; unacknowledged and unsent data
%define TCP_LISTEN 0
%define TCP_SYN_RECEIVED 1
%define TCP_ESTABLISHED 2
%define TCP_DEAD 3
%define TCP_MSS 1460
section .text

; Bring up the network: interface, link and address. eax = 0 on success.
net_start:
    push rbx
    push r12
    mov esi,net_searching
    call os_puts
.locate:
    mov ecx,2                       ; ByProtocol
    mov edx,snp_guid
    xor r8d,r8d
    mov r9d,net_handle_count
    mov qword [efi_arg5],net_handles
    mov rax,[efi_bs]
    mov rax,[rax+312]               ; LocateHandleBuffer
    call efi_call
    test rax,rax
    jz .found
    cmp byte [net_connected],0
    jne .no_interface
    mov byte [net_connected],1      ; the firmware binds network drivers on demand
    xor ecx,ecx                     ; AllHandles
    xor edx,edx
    xor r8d,r8d
    mov r9d,net_handle_count
    mov qword [efi_arg5],net_handles
    mov rax,[efi_bs]
    mov rax,[rax+312]
    call efi_call
    test rax,rax
    jnz .no_interface
    xor ebx,ebx
.connect:
    cmp rbx,[net_handle_count]
    jae .locate
    mov rax,[net_handles]
    mov rcx,[rax+rbx*8]
    xor edx,edx
    xor r8d,r8d
    mov r9d,1
    mov rax,[efi_bs]
    mov rax,[rax+264]               ; ConnectController, recursive
    call efi_call
    inc rbx
    jmp .connect
.found:
    xor ebx,ebx
.try:
    cmp rbx,[net_handle_count]
    jae .no_link
    mov rax,[net_handles]
    mov rcx,[rax+rbx*8]
    mov [net_handle],rcx
    mov edx,snp_guid
    mov r8d,net_snp
    mov r9,[efi_image_handle]
    mov qword [efi_arg5],0
    mov qword [efi_arg6],0x20       ; EXCLUSIVE: detach the firmware's own IP stack
    mov rax,[efi_bs]
    mov rax,[rax+280]               ; OpenProtocol
    call efi_call
    test rax,rax
    jnz .next
    call net_link
    test eax,eax
    jnz .linked
    mov rcx,[net_handle]
    mov edx,snp_guid
    mov r8,[efi_image_handle]
    xor r9d,r9d
    mov rax,[efi_bs]
    mov rax,[rax+288]               ; CloseProtocol
    call efi_call
.next:
    inc rbx
    jmp .try
.linked:
    cmp dword [net_ip],0
    jne .address                    ; ip= on the boot command line
    call dhcp
    test eax,eax
    jnz .no_dhcp
.address:
    mov edi,message_out
    mov esi,net_ready_text
    call put_text
    mov eax,[net_ip]
    call put_ip
    cmp dword [net_router],0
    je .shown
    mov esi,net_router_text
    call put_text
    mov eax,[net_router]
    call put_ip
.shown:
    mov byte [rdi],10
    inc rdi
    mov esi,message_out
    mov rdx,rdi
    sub rdx,rsi
    call chat_write
    xor eax,eax
    jmp .done
.no_interface:
    mov esi,net_no_interface
    jmp .error
.no_link:
    mov esi,net_no_link
    jmp .error
.no_dhcp:
    mov esi,net_no_dhcp
.error:
    call os_puts
    mov eax,-1
.done:
    pop r12
    pop rbx
    ret

; Start the opened interface and wait up to 6 s for a cable. eax = 1 with link.
net_link:
    push rbx
    mov rax,[net_snp]
    mov rbx,[rax+SNP_MODE]
    mov [net_mode],rbx
    mov eax,[rbx+552]               ; CurrentAddress
    mov [net_mac],eax
    mov ax,[rbx+556]
    mov [net_mac+4],ax
    cmp dword [rbx],0
    jne .started
    mov rcx,[net_snp]
    mov rax,[rcx+SNP_START]
    call efi_call
.started:
    cmp dword [rbx],1
    jne .initialized
    mov rcx,[net_snp]
    xor edx,edx
    xor r8d,r8d
    mov rax,[rcx+SNP_INITIALIZE]
    call efi_call
.initialized:
    cmp dword [rbx],2
    jne .none
    mov rcx,[net_snp]
    mov edx,5                       ; unicast + broadcast
    xor r8d,r8d
    xor r9d,r9d
    mov qword [efi_arg5],0
    mov qword [efi_arg6],0
    mov rax,[rcx+SNP_FILTERS]
    call efi_call
    cmp byte [rbx+651],0            ; MediaPresentSupported
    je .up
    mov ecx,6000
    call deadline_ms
    mov [net_deadline],rax
.media:
    mov rcx,[net_snp]
    xor edx,edx
    xor r8d,r8d
    mov rax,[rcx+SNP_STATUS]        ; refreshes MediaPresent
    call efi_call
    cmp byte [rbx+652],0
    jne .up
    rdtsc
    shl rdx,32
    or rax,rdx
    cmp rax,[net_deadline]
    jb .media
.none:
    xor eax,eax
    pop rbx
    ret
.up:
    mov ecx,500                     ; a fresh link may drop the first frames
    call delay_ms
    mov eax,1
    pop rbx
    ret

; ---- Ethernet frames ----

; Next received frame in rx_frame. eax = length or 0.
net_receive:
    mov qword [rx_length],2048
    mov rcx,[net_snp]
    xor edx,edx
    mov r8d,rx_length
    mov r9d,rx_frame
    mov qword [efi_arg5],0
    mov qword [efi_arg6],0
    mov qword [efi_arg7],0
    mov rax,[rcx+SNP_RECEIVE]
    call efi_call
    test rax,rax
    jnz .none
    mov eax,[rx_length]
    cmp eax,14
    jb .none
    ret
.none:
    xor eax,eax
    ret

; Send tx_frame, ecx bytes, and wait until the driver gives the buffer back.
net_transmit:
    push rbx
    mov eax,60
    cmp ecx,eax
    jae .size
    mov edi,ecx
    add rdi,tx_frame
    mov edx,ecx
    mov ecx,eax
    sub ecx,edx
    xor eax,eax
    rep stosb
    mov ecx,60
.size:
    mov r8d,ecx
    mov rcx,[net_snp]
    xor edx,edx
    mov r9d,tx_frame
    mov qword [efi_arg5],0
    mov qword [efi_arg6],0
    mov qword [efi_arg7],0
    mov rax,[rcx+SNP_TRANSMIT]
    call efi_call
    test rax,rax
    jnz .done
    mov ecx,20
    call deadline_ms
    mov rbx,rax
.recycle:
    mov qword [tx_recycled],0
    mov rcx,[net_snp]
    xor edx,edx
    mov r8d,tx_recycled
    mov rax,[rcx+SNP_STATUS]
    call efi_call
    cmp qword [tx_recycled],0
    jne .done
    rdtsc
    shl rdx,32
    or rax,rdx
    cmp rax,rbx
    jb .recycle
.done:
    pop rbx
    ret

; Handle every frame waiting in the driver, then the TCP timer.
net_poll:
    push r12
    mov r12d,64
.frame:
    call net_receive
    test eax,eax
    jz .timer
    call net_frame
    dec r12d
    jnz .frame
.timer:
    call tcp_timer
    pop r12
    ret

net_frame:
    push rbx
    call .dispatch
    pop rbx
    ret
.dispatch:
    cmp word [rx_frame+12],0x0608
    je arp_frame
    cmp word [rx_frame+12],0x0008
    je ip_frame
    ret

; Answer "who has our address".
arp_frame:
    cmp dword [rx_length],42
    jb .done
    cmp word [rx_frame+20],0x0100
    jne .done
    mov eax,[net_ip]
    test eax,eax
    jz .done
    cmp [rx_frame+38],eax
    jne .done
    mov eax,[rx_frame+22]
    mov [tx_frame],eax
    mov [tx_frame+32],eax
    mov ax,[rx_frame+26]
    mov [tx_frame+4],ax
    mov [tx_frame+36],ax
    mov eax,[net_mac]
    mov [tx_frame+6],eax
    mov [tx_frame+22],eax
    mov ax,[net_mac+4]
    mov [tx_frame+10],ax
    mov [tx_frame+26],ax
    mov word [tx_frame+12],0x0608
    mov dword [tx_frame+14],0x00080100
    mov dword [tx_frame+18],0x02000406
    mov eax,[net_ip]
    mov [tx_frame+28],eax
    mov eax,[rx_frame+28]
    mov [tx_frame+38],eax
    mov ecx,42
    jmp net_transmit
.done:
    ret

; IPv4 addressed to us: ping and TCP.
ip_frame:
    movzx eax,byte [rx_frame+14]
    mov ecx,eax
    shr ecx,4
    cmp ecx,4
    jne .drop
    and eax,15
    shl eax,2
    cmp eax,20
    jb .drop
    mov [ip_header],eax
    movzx ecx,word [rx_frame+16]
    xchg cl,ch
    mov [ip_total],ecx
    cmp ecx,eax
    jb .drop
    mov edx,[rx_length]
    sub edx,14
    cmp ecx,edx
    ja .drop
    test word [rx_frame+20],0xff3f  ; fragments are not reassembled
    jnz .drop
    mov edx,[net_ip]
    test edx,edx
    jz .drop
    cmp [rx_frame+30],edx
    jne .drop
    mov al,[rx_frame+23]
    cmp al,6
    je tcp_segment
    cmp al,1
    je icmp_packet
.drop:
    ret

; Echo request -> echo reply with the same identifier and data.
icmp_packet:
    mov eax,[ip_header]
    cmp byte [rx_frame+14+rax],8
    jne .done
    mov ecx,[ip_total]
    cmp ecx,1500
    ja .done
    lea esi,[rx_frame+14]
    mov edi,tx_frame+14
    rep movsb
    call reply_ethernet
    mov eax,[rx_frame+26+4]         ; swap addresses
    mov [tx_frame+26],eax
    mov eax,[rx_frame+26]
    mov [tx_frame+30],eax
    mov byte [tx_frame+22],64
    mov eax,[ip_header]
    lea rsi,[tx_frame+14+rax]
    mov byte [rsi],0
    mov word [rsi+2],0
    mov ecx,[ip_total]
    sub ecx,eax
    xor eax,eax
    call checksum
    mov [rsi+2],ax
    call ip_checksum
    mov ecx,[ip_total]
    add ecx,14
    jmp net_transmit
.done:
    ret

; tx_frame Ethernet header back to the sender of rx_frame.
reply_ethernet:
    mov eax,[rx_frame+6]
    mov [tx_frame],eax
    mov ax,[rx_frame+10]
    mov [tx_frame+4],ax
    mov eax,[net_mac]
    mov [tx_frame+6],eax
    mov ax,[net_mac+4]
    mov [tx_frame+10],ax
    mov word [tx_frame+12],0x0008
    ret

; Header checksum of the IPv4 packet in tx_frame.
ip_checksum:
    push rsi
    mov word [tx_frame+24],0
    mov esi,tx_frame+14
    movzx ecx,byte [rsi]
    and ecx,15
    shl ecx,2
    xor eax,eax
    call checksum
    mov [tx_frame+24],ax
    pop rsi
    ret

; rsi = data, ecx = bytes, eax = partial sum. ax = final checksum, stored as is.
checksum:
    push rsi
    push rcx
.word:
    cmp ecx,2
    jb .odd
    movzx edx,word [rsi]
    xchg dl,dh
    add eax,edx
    add rsi,2
    sub ecx,2
    jmp .word
.odd:
    test ecx,ecx
    jz .fold
    movzx edx,byte [rsi]
    shl edx,8
    add eax,edx
.fold:
    mov edx,eax
    shr edx,16
    and eax,0xffff
    add eax,edx
    mov edx,eax
    shr edx,16
    add eax,edx
    not eax
    xchg al,ah
    pop rcx
    pop rsi
    ret

; eax = pseudo-header sum for TCP between two addresses: esi = source, edi =
; destination (network order), ecx = TCP length.
pseudo_sum:
    lea eax,[rcx+6]
    movzx edx,si
    xchg dl,dh
    add eax,edx
    mov edx,esi
    shr edx,16
    xchg dl,dh
    add eax,edx
    movzx edx,di
    xchg dl,dh
    add eax,edx
    mov edx,edi
    shr edx,16
    xchg dl,dh
    add eax,edx
    ret

; ---- TCP ----

tcp_segment:
    mov eax,[ip_header]
    lea rbx,[rx_frame+14+rax]       ; TCP header
    mov ecx,[ip_total]
    sub ecx,eax
    cmp ecx,20
    jb .drop
    mov [seg_length],ecx
    movzx edx,byte [rbx+12]
    shr edx,4
    shl edx,2
    cmp edx,20
    jb .drop
    cmp edx,ecx
    ja .drop
    mov [seg_header],edx
    ; Verify the checksum with the pseudo header.
    push rbx
    mov esi,[rx_frame+26]
    mov edi,[rx_frame+30]
    call pseudo_sum
    pop rbx
    mov rsi,rbx
    mov ecx,[seg_length]
    call checksum
    test ax,ax
    jnz .drop
    mov eax,[rbx+4]
    bswap eax
    mov [seg_seq],eax
    mov eax,[rbx+8]
    bswap eax
    mov [seg_ack],eax
    mov al,[rbx+13]
    mov [seg_flags],al
    movzx eax,word [rbx+14]
    xchg al,ah
    mov [seg_window],eax
    mov eax,[seg_length]
    sub eax,[seg_header]
    mov [seg_data_length],eax
    mov eax,[seg_header]
    add rax,rbx
    mov [seg_data],rax
    mov ax,[rbx+2]
    cmp ax,[server_port_be]
    jne .reset
    cmp byte [tcp_state],TCP_LISTEN
    je .listen
    mov eax,[rx_frame+26]
    cmp eax,[peer_ip]
    jne .other
    mov ax,[rbx]
    cmp ax,[peer_port]
    jne .other
    jmp tcp_connection
.other:
    test byte [seg_flags],0x02      ; another client waits: its SYN is retried later
    jnz .drop
    jmp .reset
.listen:
    mov al,[seg_flags]
    and al,0x17                     ; SYN, RST, ACK, FIN
    cmp al,0x02
    jne .reset
    jmp tcp_open
.reset:
    test byte [seg_flags],0x04
    jnz .drop
    call tcp_reset
.drop:
    ret

; A SYN while listening: remember the client and answer SYN+ACK.
tcp_open:
    mov eax,[rx_frame+6]
    mov [peer_mac],eax
    mov ax,[rx_frame+10]
    mov [peer_mac+4],ax
    mov eax,[rx_frame+26]
    mov [peer_ip],eax
    mov ax,[rbx]
    mov [peer_port],ax
    mov eax,[seg_seq]
    inc eax
    mov [rcv_nxt],eax
    rdtsc
    mov [snd_una],eax
    inc eax
    mov [snd_nxt],eax
    mov eax,[seg_window]
    mov [snd_wnd],eax
    mov dword [peer_mss],536
    ; MSS option: kind 2, length 4.
    lea rsi,[rbx+20]
    mov ecx,[seg_header]
    sub ecx,20
.option:
    cmp ecx,4
    jb .options_done
    mov al,[rsi]
    test al,al
    jz .options_done
    cmp al,1
    jne .kind
    inc rsi
    dec ecx
    jmp .option
.kind:
    movzx edx,byte [rsi+1]
    cmp edx,2
    jb .options_done
    cmp al,2
    jne .skip
    cmp edx,4
    jne .skip
    movzx eax,word [rsi+2]
    xchg al,ah
    cmp eax,TCP_MSS
    jbe .mss
    mov eax,TCP_MSS
.mss:
    cmp eax,64
    jb .skip
    mov [peer_mss],eax
.skip:
    add rsi,rdx
    sub ecx,edx
    jg .option
.options_done:
    xor eax,eax
    mov [rx_read],eax
    mov [rx_write],eax
    mov [tx_start],eax
    mov [tx_count],eax
    mov [peer_fin],al
    mov [fin_wanted],al
    mov [fin_sent],al
    mov [fin_acked],al
    mov [retries],eax
    mov dword [rto_ms],300
    mov byte [tcp_state],TCP_SYN_RECEIVED
    call tcp_send_syn
    ret

tcp_send_syn:
    call tcp_stamp
    mov eax,[snd_una]
    mov [out_seq],eax
    mov byte [out_flags],0x12       ; SYN, ACK
    mov dword [out_length],0
    mov byte [out_mss],1
    jmp tcp_send

; Segments of the current connection.
tcp_connection:
    test byte [seg_flags],0x04
    jz .no_reset
    mov byte [tcp_state],TCP_DEAD
    ret
.no_reset:
    test byte [seg_flags],0x02
    jz .ack
    cmp byte [tcp_state],TCP_SYN_RECEIVED
    jne .ack_only                   ; a stray SYN on an open connection
    jmp tcp_send_syn                ; our SYN+ACK was lost
.ack:
    test byte [seg_flags],0x10
    jz .done
    mov eax,[seg_window]
    mov [snd_wnd],eax
    mov eax,[seg_ack]
    sub eax,[snd_una]               ; newly acknowledged
    mov ecx,[snd_nxt]
    sub ecx,[snd_una]               ; in flight
    test eax,eax
    jz .data
    cmp eax,ecx
    ja .data                        ; acknowledges nothing we sent
    cmp byte [tcp_state],TCP_SYN_RECEIVED
    jne .advance
    mov byte [tcp_state],TCP_ESTABLISHED
    mov eax,[seg_ack]
    mov [snd_una],eax
    jmp .acked
.advance:
    mov edx,[seg_ack]
    mov [snd_una],edx
    cmp byte [fin_sent],0
    je .data_acked
    cmp edx,[snd_nxt]
    jne .data_acked
    mov byte [fin_acked],1
    mov dword [fin_sent_count],0
    dec eax                         ; the FIN takes one sequence number
.data_acked:
    mov ecx,[tx_count]
    cmp eax,ecx
    cmova eax,ecx
    sub [tx_count],eax
    add eax,[tx_start]
    and eax,TX_SIZE-1
    mov [tx_start],eax
.acked:
    mov dword [retries],0
    mov dword [rto_ms],300
    call tcp_stamp
.data:
    cmp byte [tcp_state],TCP_ESTABLISHED
    jne .done
    mov ecx,[seg_data_length]
    test ecx,ecx
    jz .fin
    mov eax,[seg_seq]
    cmp eax,[rcv_nxt]
    jne .ack_only                   ; out of order or repeated: ask again
    mov eax,[rx_write]
    sub eax,[rx_read]
    mov edx,RX_SIZE
    sub edx,eax                     ; free space
    cmp ecx,edx
    cmova ecx,edx
    mov [seg_taken],ecx
    mov rsi,[seg_data]
.copy:
    test ecx,ecx
    jz .copied
    mov eax,[rx_write]
    and eax,RX_SIZE-1
    mov dl,[rsi]
    mov [rx_ring+rax],dl
    inc dword [rx_write]
    inc rsi
    dec ecx
    jmp .copy
.copied:
    mov eax,[seg_taken]
    add [rcv_nxt],eax
    cmp eax,[seg_data_length]
    jne .ack_only                   ; the rest returns when the ring drains
.fin:
    test byte [seg_flags],0x01
    jz .acknowledge
    mov eax,[seg_seq]
    add eax,[seg_data_length]
    cmp eax,[rcv_nxt]
    jne .ack_only
    inc dword [rcv_nxt]
    mov byte [peer_fin],1
    jmp .ack_only
.acknowledge:
    cmp dword [seg_data_length],0
    je .output
.ack_only:
    call tcp_send_ack
.output:
    jmp tcp_output
.done:
    ret

tcp_send_ack:
    mov eax,[snd_nxt]
    mov [out_seq],eax
    mov byte [out_flags],0x10
    mov dword [out_length],0
    mov byte [out_mss],0
    jmp tcp_send

; Send queued data the window allows, then a FIN when asked.
tcp_output:
    cmp byte [tcp_state],TCP_ESTABLISHED
    jne .done
.segment:
    mov eax,[snd_nxt]
    sub eax,[snd_una]
    sub eax,[fin_sent_count]        ; data bytes in flight
    mov edx,[tx_count]
    sub edx,eax                     ; not yet sent
    jbe .fin
    mov ecx,[snd_wnd]
    mov r8d,32768
    cmp ecx,r8d
    cmova ecx,r8d
    sub ecx,eax
    jbe .done                       ; window full
    cmp edx,ecx
    cmova edx,ecx
    mov ecx,[peer_mss]
    cmp edx,ecx
    cmova edx,ecx
    mov [out_length],edx
    test eax,eax
    jnz .copy
    call tcp_stamp                  ; first byte in flight starts the timer
    xor eax,eax
.copy:
    mov ecx,[out_length]
    add eax,[tx_start]
    mov edi,segment_data
.byte:
    and eax,TX_SIZE-1
    mov dl,[tx_ring+rax]
    mov [rdi],dl
    inc eax
    inc rdi
    dec ecx
    jnz .byte
    mov eax,[snd_nxt]
    mov [out_seq],eax
    mov byte [out_flags],0x18       ; PSH, ACK
    mov byte [out_mss],0
    call tcp_send
    mov eax,[out_length]
    add [snd_nxt],eax
    jmp .segment
.fin:
    cmp byte [fin_wanted],0
    je .done
    cmp byte [fin_sent],0
    jne .done
    mov eax,[snd_nxt]
    cmp eax,[snd_una]
    jne .fin_send
    call tcp_stamp
.fin_send:
    mov eax,[snd_nxt]
    mov [out_seq],eax
    mov byte [out_flags],0x11       ; FIN, ACK
    mov dword [out_length],0
    mov byte [out_mss],0
    call tcp_send
    inc dword [snd_nxt]
    mov byte [fin_sent],1
    mov dword [fin_sent_count],1
.done:
    ret

; Retransmit from the oldest unacknowledged byte when the timer expires.
tcp_timer:
    cmp byte [tcp_state],TCP_SYN_RECEIVED
    je .check
    cmp byte [tcp_state],TCP_ESTABLISHED
    jne .done
    mov eax,[snd_nxt]
    cmp eax,[snd_una]
    je .done
.check:
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,[last_send]
    xor edx,edx
    div qword [tsc_per_ms]
    cmp eax,[rto_ms]
    jb .done
    inc dword [retries]
    cmp dword [retries],8
    ja .dead
    mov eax,[rto_ms]
    add eax,eax
    mov ecx,4000
    cmp eax,ecx
    cmova eax,ecx
    mov [rto_ms],eax
    cmp byte [tcp_state],TCP_SYN_RECEIVED
    je tcp_send_syn
    mov eax,[snd_una]
    mov [snd_nxt],eax               ; go back to the first unacknowledged byte
    mov byte [fin_sent],0
    mov dword [fin_sent_count],0
    call tcp_stamp
    jmp tcp_output
.dead:
    mov byte [tcp_state],TCP_DEAD
.done:
    ret

tcp_stamp:
    rdtsc
    shl rdx,32
    or rax,rdx
    mov [last_send],rax
    ret

; Reset for the segment in rx_frame (rbx = its TCP header).
tcp_reset:
    call reply_ethernet
    mov eax,[rx_frame+26]
    mov [reset_ip],eax
    mov ax,[rbx]
    mov [reset_port],ax
    test byte [seg_flags],0x10
    jz .no_ack
    mov eax,[seg_ack]
    mov [out_seq],eax
    mov byte [out_flags],0x04
    mov dword [out_ack_override],0
    jmp .send
.no_ack:
    mov dword [out_seq],0
    mov eax,[seg_seq]
    add eax,[seg_data_length]
    test byte [seg_flags],0x03
    jz .ack
    inc eax
.ack:
    mov [out_ack_override],eax
    mov byte [out_flags],0x14       ; RST, ACK
.send:
    mov dword [out_length],0
    mov byte [out_mss],0
    mov byte [out_to_reset],1
    call tcp_send
    mov byte [out_to_reset],0
    ret

; One segment from out_* (data in segment_data) to the peer, or to the
; reset target when out_to_reset is set.
tcp_send:
    push rbx
    cmp byte [out_to_reset],0
    jne .addressed
    mov eax,[peer_mac]
    mov [tx_frame],eax
    mov ax,[peer_mac+4]
    mov [tx_frame+4],ax
    mov eax,[net_mac]
    mov [tx_frame+6],eax
    mov ax,[net_mac+4]
    mov [tx_frame+10],ax
    mov word [tx_frame+12],0x0008
    mov eax,[peer_ip]
    mov [reset_ip],eax
    mov ax,[peer_port]
    mov [reset_port],ax
    mov eax,[rcv_nxt]
    mov [out_ack_override],eax
.addressed:
    movzx ebx,byte [out_mss]
    shl ebx,2
    add ebx,20                      ; TCP header length
    mov ecx,[out_length]
    add ecx,ebx
    mov [out_tcp_length],ecx
    ; IPv4 header
    mov dword [tx_frame+14],0x00000045
    lea eax,[rcx+20]
    xchg al,ah
    mov [tx_frame+16],ax
    inc word [ip_id]
    mov ax,[ip_id]
    mov [tx_frame+18],ax
    mov word [tx_frame+20],0x0040   ; don't fragment
    mov word [tx_frame+22],0x0640   ; TTL 64, TCP
    mov eax,[net_ip]
    mov [tx_frame+26],eax
    mov eax,[reset_ip]
    mov [tx_frame+30],eax
    call ip_checksum
    ; TCP header
    mov ax,[server_port_be]
    mov [tx_frame+34],ax
    mov ax,[reset_port]
    mov [tx_frame+36],ax
    mov eax,[out_seq]
    bswap eax
    mov [tx_frame+38],eax
    mov eax,[out_ack_override]
    bswap eax
    mov [tx_frame+42],eax
    mov eax,ebx
    shl eax,2                       ; data offset in the high nibble
    mov [tx_frame+46],al
    mov al,[out_flags]
    mov [tx_frame+47],al
    mov eax,[rx_write]
    sub eax,[rx_read]
    mov ecx,RX_SIZE
    sub ecx,eax
    mov eax,65535
    cmp ecx,eax
    cmova ecx,eax
    xchg cl,ch
    mov [tx_frame+48],cx
    mov dword [tx_frame+50],0       ; checksum, urgent pointer
    cmp byte [out_mss],0
    je .payload
    mov dword [tx_frame+54],0xb4050402 ; MSS 1460
.payload:
    mov ecx,[out_length]
    lea edi,[tx_frame+34+rbx]
    mov esi,segment_data
    rep movsb
    mov esi,[net_ip]
    mov edi,[reset_ip]
    mov ecx,[out_tcp_length]
    call pseudo_sum
    mov esi,tx_frame+34
    mov ecx,[out_tcp_length]
    call checksum
    mov [tx_frame+50],ax
    mov ecx,[out_tcp_length]
    add ecx,34
    call net_transmit
    pop rbx
    ret

; ---- the transport used by server.asm ----

net_listen:
    movzx eax,word [server_port]
    xchg al,ah
    mov [server_port_be],ax
    mov byte [tcp_state],TCP_LISTEN
    xor eax,eax
    ret

; Wait for a client. Idle time is spent halted between firmware timer ticks.
net_accept:
    cmp byte [tcp_state],TCP_ESTABLISHED
    je .ready
    cmp byte [tcp_state],TCP_DEAD
    jne .poll
    mov byte [tcp_state],TCP_LISTEN
.poll:
    call net_poll
    cmp byte [tcp_state],TCP_LISTEN
    jne net_accept
    hlt
    jmp net_accept
.ready:
    mov ecx,60000
    call deadline_ms
    mov [net_deadline],rax
    xor eax,eax
    ret

; rsi = buffer, edx = capacity. rax = bytes, 0 when the client finished
; sending, negative when the connection failed or stalled for a minute.
net_recv:
    push rbx
    push r12
    mov rbx,rsi
    mov r12d,edx
.wait:
    mov ecx,[rx_write]
    sub ecx,[rx_read]
    jnz .data
    cmp byte [peer_fin],0
    jne .eof
    cmp byte [tcp_state],TCP_ESTABLISHED
    jne .error
    call net_poll
    rdtsc
    shl rdx,32
    or rax,rdx
    cmp rax,[net_deadline]
    jb .wait
.error:
    mov rax,-1
    jmp .done
.eof:
    xor eax,eax
    jmp .done
.data:
    cmp ecx,r12d
    cmova ecx,r12d
    mov r8d,ecx
    mov rdi,rbx
.copy:
    mov eax,[rx_read]
    and eax,RX_SIZE-1
    mov dl,[rx_ring+rax]
    mov [rdi],dl
    inc dword [rx_read]
    inc rdi
    dec ecx
    jnz .copy
    push r8
    call tcp_send_ack               ; window update
    mov ecx,60000
    call deadline_ms
    mov [net_deadline],rax
    pop rax
.done:
    pop r12
    pop rbx
    ret

; rsi = bytes, rdx = length. eax = 0 once queued, -1 if the connection failed.
net_send:
    push rbx
    push r12
    mov rbx,rsi
    mov r12,rdx
    mov ecx,60000
    call deadline_ms
    mov [net_deadline],rax
.more:
    test r12,r12
    jz .sent
    cmp byte [tcp_state],TCP_ESTABLISHED
    jne .error
    mov ecx,TX_SIZE
    sub ecx,[tx_count]
    jz .flush
    cmp rcx,r12
    cmova rcx,r12
    sub r12,rcx
.copy:
    mov eax,[tx_start]
    add eax,[tx_count]
    and eax,TX_SIZE-1
    mov dl,[rbx]
    mov [tx_ring+rax],dl
    inc dword [tx_count]
    inc rbx
    dec ecx
    jnz .copy
    mov ecx,60000
    call deadline_ms
    mov [net_deadline],rax
.flush:
    call tcp_output
    call net_poll
    rdtsc
    shl rdx,32
    or rax,rdx
    cmp rax,[net_deadline]
    jb .more
.error:
    mov eax,-1
    jmp .done
.sent:
    call tcp_output
    call net_poll
    xor eax,eax
.done:
    pop r12
    pop rbx
    ret

; Deliver what is queued, close with FIN and wait up to 5 s for the client.
net_close:
    cmp byte [tcp_state],TCP_ESTABLISHED
    jne .listen
    mov byte [fin_wanted],1
    mov ecx,5000
    call deadline_ms
    mov [net_deadline],rax
.wait:
    call tcp_output
    call net_poll
    cmp byte [tcp_state],TCP_ESTABLISHED
    jne .listen
    cmp byte [fin_acked],0
    jne .peer
    rdtsc
    shl rdx,32
    or rax,rdx
    cmp rax,[net_deadline]
    jb .wait
    jmp .listen
.peer:
    ; Our data and FIN arrived; acknowledge the client's FIN if it comes soon.
    mov ecx,300
    call deadline_ms
    mov [net_deadline],rax
.peer_wait:
    cmp byte [peer_fin],0
    jne .listen
    call net_poll
    rdtsc
    shl rdx,32
    or rax,rdx
    cmp rax,[net_deadline]
    jb .peer_wait
.listen:
    mov byte [tcp_state],TCP_LISTEN
    mov dword [fin_sent_count],0
    ret

; ---- DHCP: DISCOVER, OFFER, REQUEST, ACK ----

dhcp:
    push rbx
    push r12
    mov r12d,4                      ; attempts
.attempt:
    rdtsc
    mov [dhcp_xid],eax
    mov byte [dhcp_type],1
    call dhcp_send
    mov ebx,2                       ; OFFER
    call dhcp_wait
    test eax,eax
    jz .retry
    mov eax,[dhcp_offer]
    mov [dhcp_requested],eax
    mov byte [dhcp_type],3
    call dhcp_send
    mov ebx,5                       ; ACK
    call dhcp_wait
    test eax,eax
    jz .retry
    mov eax,[dhcp_offer]
    mov [net_ip],eax
    xor eax,eax
    jmp .done
.retry:
    dec r12d
    jnz .attempt
    mov eax,-1
.done:
    pop r12
    pop rbx
    ret

; Broadcast a DISCOVER (dhcp_type 1) or REQUEST (3).
dhcp_send:
    mov edi,tx_frame
    mov ecx,342
    xor eax,eax
    rep stosb
    mov dword [tx_frame],-1
    mov word [tx_frame+4],-1
    mov eax,[net_mac]
    mov [tx_frame+6],eax
    mov [tx_frame+70],eax
    mov ax,[net_mac+4]
    mov [tx_frame+10],ax
    mov [tx_frame+74],ax
    mov word [tx_frame+12],0x0008
    mov byte [tx_frame+14],0x45
    mov word [tx_frame+16],0x4801   ; 328 bytes
    mov word [tx_frame+22],0x1140   ; TTL 64, UDP
    mov dword [tx_frame+30],-1
    mov word [tx_frame+34],0x4400   ; 68 -> 67
    mov word [tx_frame+36],0x4300
    mov word [tx_frame+38],0x3401   ; UDP length 308
    mov dword [tx_frame+42],0x00060101
    mov eax,[dhcp_xid]
    mov [tx_frame+46],eax
    mov word [tx_frame+52],0x0080   ; broadcast replies
    mov dword [tx_frame+278],0x63538263
    mov byte [tx_frame+282],53
    mov byte [tx_frame+283],1
    mov al,[dhcp_type]
    mov [tx_frame+284],al
    mov dword [tx_frame+285],0x03010237 ; 55: subnet, router
    lea edi,[tx_frame+289]
    cmp byte [dhcp_type],3
    jne .end
    mov word [rdi],0x0432           ; 50: requested address
    mov eax,[dhcp_requested]
    mov [rdi+2],eax
    mov word [rdi+6],0x0436         ; 54: server identifier
    mov eax,[dhcp_server]
    mov [rdi+8],eax
    add edi,12
.end:
    mov byte [rdi],255
    call ip_checksum
    mov ecx,342
    jmp net_transmit

; ebx = expected message type. Waits up to 3 s. eax = 1 when it arrived.
dhcp_wait:
    mov ecx,3000
    call deadline_ms
    mov [net_deadline],rax
.poll:
    call net_receive
    test eax,eax
    jz .idle
    call dhcp_reply
    cmp eax,ebx
    je .yes
    cmp eax,6                       ; NAK
    je .no
    jmp .poll
.idle:
    rdtsc
    shl rdx,32
    or rax,rdx
    cmp rax,[net_deadline]
    jb .poll
.no:
    xor eax,eax
    ret
.yes:
    mov eax,1
    ret

; rx_frame -> eax = DHCP message type for our transaction, else 0.
dhcp_reply:
    xor eax,eax
    cmp word [rx_frame+12],0x0008
    jne .done
    cmp byte [rx_frame+23],17
    jne .done
    movzx ecx,byte [rx_frame+14]
    and ecx,15
    lea rsi,[rx_frame+14+rcx*4]     ; UDP
    cmp word [rsi],0x4300
    jne .done
    cmp word [rsi+2],0x4400
    jne .done
    add rsi,8
    cmp byte [rsi],2
    jne .done
    mov edx,[dhcp_xid]
    cmp [rsi+4],edx
    jne .done
    cmp dword [rsi+236],0x63538263
    jne .done
    mov edx,[rsi+16]
    mov [dhcp_offer],edx
    mov ecx,[rx_length]
    add rcx,rx_frame
    add rsi,240
    xor edx,edx                     ; message type
.option:
    cmp rsi,rcx
    jae .parsed
    movzx eax,byte [rsi]
    cmp eax,255
    je .parsed
    test eax,eax
    jnz .tlv
    inc rsi
    jmp .option
.tlv:
    cmp eax,53
    jne .server
    movzx edx,byte [rsi+2]
    jmp .skip
.server:
    cmp eax,54
    jne .router
    mov eax,[rsi+2]
    mov [dhcp_server],eax
    jmp .skip
.router:
    cmp eax,3
    jne .skip
    mov eax,[rsi+2]
    mov [net_router],eax
.skip:
    movzx eax,byte [rsi+1]
    lea rsi,[rsi+rax+2]
    jmp .option
.parsed:
    mov eax,edx
.done:
    ret

; ip=A.B.C.D on the boot command line: rsi = the address text.
net_static_ip:
    xor r8d,r8d
    xor ecx,ecx
.octet:
    xor eax,eax
    mov r9,rsi
.digit:
    movzx edx,byte [rsi]
    sub edx,'0'
    cmp edx,9
    ja .end
    imul eax,eax,10
    add eax,edx
    cmp eax,255
    ja fail
    inc rsi
    jmp .digit
.end:
    cmp rsi,r9
    je fail
    shl eax,cl
    or r8d,eax
    add ecx,8
    mov al,[rsi]
    inc rsi
    cmp ecx,32
    je .last
    cmp al,'.'
    jne fail
    jmp .octet
.last:
    test al,al
    jnz fail
    mov [net_ip],r8d
    ret

section .rodata
snp_guid:
    dd 0xA19832B9
    dw 0xAC25,0x11D3
    db 0x9A,0x2D,0x00,0x90,0x27,0x3F,0xC1,0x4D
net_searching: db "Network: starting the firmware Ethernet driver",0xe2,0x80,0xa6,10,0
net_ready_text: db "Network: address ",0
net_router_text: db ", router ",0
net_no_interface: db "Network: the firmware exposes no Ethernet interface. Enable 'Network Stack' or 'PXE' in the BIOS setup.",10,0
net_no_link: db "Network: no Ethernet link. Connect a cable and restart.",10,0
net_no_dhcp: db "Network: no DHCP answer. Restart, or set ip= in the boot options.",10,0

section .data
server_port: dw 8080

section .bss
alignb 8
net_snp: resq 1
net_mode: resq 1
net_handle: resq 1
net_handles: resq 1
net_handle_count: resq 1
net_deadline: resq 1
rx_length: resq 1
tx_recycled: resq 1
last_send: resq 1
seg_data: resq 1
net_ip: resd 1
net_router: resd 1
dhcp_xid: resd 1
dhcp_offer: resd 1
dhcp_server: resd 1
dhcp_requested: resd 1
ip_header: resd 1
ip_total: resd 1
seg_length: resd 1
seg_header: resd 1
seg_seq: resd 1
seg_ack: resd 1
seg_window: resd 1
seg_data_length: resd 1
seg_taken: resd 1
peer_ip: resd 1
reset_ip: resd 1
rcv_nxt: resd 1
snd_una: resd 1
snd_nxt: resd 1
snd_wnd: resd 1
peer_mss: resd 1
rx_read: resd 1
rx_write: resd 1
tx_start: resd 1
tx_count: resd 1
retries: resd 1
rto_ms: resd 1
fin_sent_count: resd 1
out_seq: resd 1
out_ack_override: resd 1
out_length: resd 1
out_tcp_length: resd 1
net_mac: resb 8
peer_mac: resb 8
peer_port: resw 1
reset_port: resw 1
server_port_be: resw 1
ip_id: resw 1
tcp_state: resb 1
seg_flags: resb 1
peer_fin: resb 1
fin_wanted: resb 1
fin_sent: resb 1
fin_acked: resb 1
out_flags: resb 1
out_mss: resb 1
out_to_reset: resb 1
net_connected: resb 1
dhcp_type: resb 1
message_out: resb 256
alignb 16
segment_data: resb 2048
rx_frame: resb 2048
tx_frame: resb 2048
rx_ring: resb RX_SIZE
tx_ring: resb TX_SIZE
section .text
