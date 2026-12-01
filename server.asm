; OpenAI-compatible HTTP server: POST /v1/chat/completions (streamed or not)
; and GET /v1/models, one connection at a time. The platform supplies the
; transport: net_listen, net_accept, net_recv, net_send and net_close, with
; net_ip and server_port for the banner. Each request carries the whole
; conversation; when it extends the tokens already in the cache, only the new
; tail is computed.
%define REQ_BYTES 1048576
%define COMPLETION_BYTES 524288
%define CHUNK_BYTES 8192
%define OUT_BYTES 4096
%define PENDING_BYTES 4096
%define KEY_BYTES 32
%define ECHO_BYTES 400
section .text

server_loop:
    call net_listen
    test eax,eax
    jnz server_listen_failed
    call engine_ready
    mov edi,out_buf
    mov esi,banner_text
    call put_text
    mov eax,[net_ip]
    call put_ip
    mov byte [rdi],':'
    inc rdi
    movzx eax,word [server_port]
    call put_uint
    mov esi,banner_tail
    call put_text
    mov esi,out_buf
    mov rdx,rdi
    sub rdx,rsi
    call chat_write
server_next:
    mov [chat_recovery_rsp],rsp
    mov r15,[model_base]
    mov byte [chat_tokenizing],0
    call net_accept
    test eax,eax
    js server_next
    call server_request
    call net_close
    jmp server_next
server_listen_failed:
    mov esi,listen_error
    mov edx,listen_error_len
    call chat_write
    mov edi,1
    jmp exit

; Abort the request in progress: rsi = message for a 400 response. Unwinds to
; the accept loop; the cache is untouched until a request passes validation.
server_fail:
    mov rsp,[chat_recovery_rsp]
    mov r15,[model_base]
    mov byte [chat_tokenizing],0
    mov byte [server_emit_on],0
    push rsi
    call restore_settings
    pop rsi
    call send_bad_request
    call net_close
    jmp server_next

server_tokenizer_error:
    mov esi,too_long_text
    jmp server_fail

json_fail:
    mov esi,json_error_text
    jmp server_fail

server_request:
    push rbx
    push rbp
    push r12
    push r13
    xor r12d,r12d                   ; bytes received
    mov dword [header_len],0
.headers:
    mov edx,REQ_BYTES-1
    sub edx,r12d
    jz .too_large
    lea rsi,[req_buf+r12]
    call net_recv
    test rax,rax
    jle .done
    add r12d,eax
    xor ecx,ecx
.find_end:
    lea eax,[rcx+4]
    cmp eax,r12d
    ja .headers
    cmp dword [req_buf+rcx],0x0a0d0a0d
    je .found_end
    inc ecx
    jmp .find_end
.found_end:
    add ecx,4
    mov [header_len],ecx
    call parse_headers
    mov eax,[body_len]
    add eax,[header_len]
    cmp eax,REQ_BYTES-1
    jae .too_large
    cmp byte [expect_continue],0
    je .body
    mov esi,continue_text
    mov edx,continue_text_len
    call net_send
.body:
    mov eax,[body_len]
    add eax,[header_len]
    cmp r12d,eax
    jae .complete
    mov edx,REQ_BYTES-1
    sub edx,r12d
    lea rsi,[req_buf+r12]
    call net_recv
    test rax,rax
    jle .done
    add r12d,eax
    jmp .body
.complete:
    mov ecx,[header_len]
    lea r12,[req_buf+rcx]           ; body
    mov eax,[body_len]
    lea r13,[r12+rax]
    mov byte [r13],0
    cmp byte [method],'O'
    je .options
    call check_key
    test eax,eax
    jz .unauthorized
    mov edi,path_chat
    call path_is
    jnz .chat
    mov edi,path_chat_short
    call path_is
    jnz .chat
    mov edi,path_models
    call path_is
    jnz .models
    mov edi,path_models_short
    call path_is
    jnz .models
    mov edi,path_root
    call path_is
    jnz .root
    mov edi,path_health
    call path_is
    jnz .root
    mov esi,status_404
    mov edx,not_found_text
    call send_error
    jmp .done
.chat:
    cmp byte [method],'P'
    jne .method
    call chat_completion
    jmp .done
.models:
    cmp byte [method],'G'
    jne .method
    mov esi,status_200
    mov edx,json_type
    mov r8d,models_body
    mov r9d,models_body_len
    call http_send
    jmp .done
.root:
    mov esi,status_200
    mov edx,json_type
    mov r8d,root_body
    mov r9d,root_body_len
    call http_send
    jmp .done
.options:
    mov esi,preflight_text
    mov edx,preflight_text_len
    call net_send
    jmp .done
.method:
    mov esi,status_405
    mov edx,method_text
    call send_error
    jmp .done
.unauthorized:
    mov esi,status_401
    mov edx,apikey_text
    call send_error
    jmp .done
.too_large:
    mov esi,status_413
    mov edx,large_text
    call send_error
.done:
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Request line and the headers this server reads.
parse_headers:
    mov qword [path_start],0
    mov dword [body_len],0
    mov qword [auth_value],0
    mov byte [expect_continue],0
    mov al,[req_buf]
    mov [method],al
    xor ecx,ecx
.method:
    cmp byte [req_buf+rcx],' '
    je .path
    cmp byte [req_buf+rcx],13
    je .lines
    inc ecx
    cmp ecx,[header_len]
    jb .method
    ret
.path:
    inc ecx
    lea rax,[req_buf+rcx]
    mov [path_start],rax
.path_end:
    mov al,[req_buf+rcx]
    cmp al,' '
    je .path_done
    cmp al,'?'
    je .path_done
    cmp al,13
    je .path_done
    inc ecx
    jmp .path_end
.path_done:
    lea rax,[req_buf+rcx]
    mov [path_end],rax
.lines:
    cmp byte [req_buf+rcx],10
    je .line
    inc ecx
    mov eax,[header_len]
    cmp ecx,eax
    jb .lines
    ret
.line:
    inc ecx
    lea rsi,[req_buf+rcx]
    mov edi,header_length
    call header_is
    jz .authorization
    mov rdx,rsi
    xor eax,eax
.digits:
    movzx r8d,byte [rdx]
    sub r8d,'0'
    cmp r8d,9
    ja .length_done
    imul rax,rax,10
    add rax,r8
    cmp rax,REQ_BYTES
    jbe .digit_ok
    mov eax,REQ_BYTES
.digit_ok:
    inc rdx
    jmp .digits
.length_done:
    mov [body_len],eax
    jmp .lines
.authorization:
    mov edi,header_authorization
    call header_is
    jz .expect
    mov [auth_value],rsi
    jmp .lines
.expect:
    mov edi,header_expect
    call header_is
    jz .lines
    cmp byte [rsi],'1'
    sete byte [expect_continue]
    jmp .lines

; rsi = header line, rdi = lowercase name with colon. ZF clear on a match,
; with rsi at the value; ZF set otherwise.
header_is:
    push rsi
.compare:
    mov dl,[rdi]
    test dl,dl
    jz .match
    mov al,[rsi]
    cmp al,'A'
    jb .same
    cmp al,'Z'
    ja .same
    or al,32
.same:
    cmp al,dl
    jne .miss
    inc rsi
    inc rdi
    jmp .compare
.match:
    cmp byte [rsi],' '
    jne .matched
    inc rsi
    jmp .match
.matched:
    add rsp,8
    or eax,1                        ; ZF clear
    ret
.miss:
    pop rsi
    xor eax,eax                     ; ZF set
    ret

; edi = path. ZF clear when the request path equals it.
path_is:
    mov rsi,[path_start]
    test rsi,rsi
    jz .no
.compare:
    cmp rsi,[path_end]
    je .end
    mov al,[rsi]
    cmp al,[rdi]
    jne .no
    inc rsi
    inc rdi
    jmp .compare
.end:
    cmp byte [rdi],0
    jne .no
    or eax,1
    ret
.no:
    xor eax,eax
    ret

; eax = 1 when no key is configured or "Bearer KEY" matches.
check_key:
    mov rdi,[api_key]
    test rdi,rdi
    jz .ok
    cmp byte [rdi],0
    je .ok
    mov rsi,[auth_value]
    test rsi,rsi
    jz .no
    mov edx,bearer_text
.prefix:
    mov al,[rdx]
    test al,al
    jz .key
    cmp al,[rsi]
    jne .no
    inc rdx
    inc rsi
    jmp .prefix
.key:
    mov al,[rdi]
    test al,al
    jz .end
    cmp al,[rsi]
    jne .no
    inc rdi
    inc rsi
    jmp .key
.end:
    cmp byte [rsi],13
    jne .no
.ok:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; rsi = status line, rdx = content type, r8 = body, r9 = body length.
http_send:
    push rbx
    push r12
    push r13
    mov r12,r8
    mov r13,r9
    mov rbx,rdx
    mov edi,out_buf
    push rsi
    mov esi,http_version
    call put_text
    pop rsi
    call put_text
    mov esi,content_type_text
    call put_text
    mov rsi,rbx
    call put_text
    mov esi,content_length_text
    call put_text
    mov eax,r13d
    call put_uint
    mov esi,common_headers
    call put_text
    mov esi,out_buf
    mov rdx,rdi
    sub rdx,rsi
    call net_send
    test eax,eax
    jnz .done
    mov rsi,r12
    mov rdx,r13
    test rdx,rdx
    jz .done
    call net_send
.done:
    pop r13
    pop r12
    pop rbx
    ret

; esi = status line, edx = message. Body: an OpenAI-style error object.
send_error:
    push rbx
    push rsi
    mov edi,error_buf
    mov esi,error_head
    push rdx
    call put_text
    pop rsi
    call put_text
    mov esi,error_tail
    call put_text
    mov r9,rdi
    sub r9d,error_buf
    mov r8d,error_buf
    pop rsi
    mov edx,json_type
    call http_send
    pop rbx
    ret

send_bad_request:
    mov edx,esi
    mov esi,status_400
    jmp send_error

; Sampling settings and limits a request may override, restored afterwards.
save_settings:
    movdqu xmm0,[sample_temperature]
    movdqu [saved_sampling],xmm0
    mov rax,[sample_temperature+16]
    mov [saved_sampling+16],rax
    mov eax,[max_new_tokens]
    mov [saved_max_tokens],eax
    mov al,[think_mode]
    mov [saved_think],al
    ret

restore_settings:
    movdqu xmm0,[saved_sampling]
    movdqu [sample_temperature],xmm0
    mov rax,[saved_sampling+16]
    mov [sample_temperature+16],rax
    mov eax,[saved_max_tokens]
    mov [max_new_tokens],eax
    mov al,[saved_think]
    mov [think_mode],al
    ret

; r12 = JSON body, r13 = its end (NUL-terminated).
chat_completion:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    call save_settings
    mov byte [think_mode],0
    mov byte [req_stream],0
    mov dword [req_max_tokens],-1
    mov dword [msg_count],0
    mov dword [json_depth],0
    mov dword [token_count],0
    mov byte [chat_tokenizing],1
    mov rsi,r12
    call json_ws
    cmp byte [rsi],'{'
    jne json_fail
    inc rsi
    call json_ws
    cmp byte [rsi],'}'
    je .parsed
.member:
    call json_key
    mov edi,key_messages
    call key_is
    jz .stream
    call parse_messages
    jmp .separator
.stream:
    mov edi,key_stream
    call key_is
    jz .max_tokens
    call json_bool
    mov [req_stream],al
    jmp .separator
.max_tokens:
    mov edi,key_max_tokens
    call key_is
    jnz .limit
    mov edi,key_max_completion
    call key_is
    jz .temperature
.limit:
    call json_null
    jnc .separator
    call json_number
    test rax,rax
    jle json_fail
    mov ecx,MAX_CONTEXT
    cmp rax,rcx
    cmova rax,rcx
    mov [req_max_tokens],eax
    jmp .separator
.temperature:
    mov edi,key_temperature
    call key_is
    jz .top_p
    call json_null
    jnc .separator
    call json_number
    xorps xmm1,xmm1
    maxss xmm0,xmm1
    minss xmm0,[five]
    movss [sample_temperature],xmm0
    jmp .separator
.top_p:
    mov edi,key_top_p
    call key_is
    jz .top_k
    call json_null
    jnc .separator
    call json_number
    xorps xmm1,xmm1
    ucomiss xmm0,xmm1
    jbe .separator
    minss xmm0,[one]
    movss [sample_top_p],xmm0
    jmp .separator
.top_k:
    mov edi,key_top_k
    call key_is
    jz .min_p
    call json_null
    jnc .separator
    call json_number
    test rax,rax
    js .separator
    mov ecx,CANDIDATES
    cmp rax,rcx
    cmova rax,rcx
    mov [sample_top_k],eax
    jmp .separator
.min_p:
    mov edi,key_min_p
    call key_is
    jz .repeat
    call json_null
    jnc .separator
    call json_number
    xorps xmm1,xmm1
    maxss xmm0,xmm1
    minss xmm0,[one]
    movss [sample_min_p],xmm0
    jmp .separator
.repeat:
    mov edi,key_repetition
    call key_is
    jz .seed
    call json_null
    jnc .separator
    call json_number
    ucomiss xmm0,[one]
    jb .separator
    minss xmm0,[two]
    movss [sample_repeat],xmm0
    jmp .separator
.seed:
    mov edi,key_seed
    call key_is
    jz .skip
    call json_null
    jnc .separator
    call json_number
    mov [sample_seed],eax
    call seed_random
    jmp .separator
.skip:
    call json_skip
.separator:
    call json_ws
    cmp byte [rsi],','
    jne .close
    inc rsi
    call json_ws
    jmp .member
.close:
    cmp byte [rsi],'}'
    jne json_fail
.parsed:
    cmp dword [msg_count],0
    jne .prompt
    mov esi,messages_text
    jmp server_fail
.prompt:
    mov edi,text_buffer
    mov esi,generation_prompt
    call copy_text
    mov esi,text_buffer
    call encode_append
    mov byte [chat_tokenizing],0
    mov ebp,[token_count]           ; the whole conversation

    ; Reuse the cache when it holds a strict prefix of this conversation.
    xor ebx,ebx
    mov ecx,[hist_len]
    test ecx,ecx
    jz .budget
    cmp ecx,ebp
    jae .budget
    mov esi,hist_ids
    mov edi,prompt_ids
    repe cmpsd
    jne .budget
    mov ebx,[hist_len]
.budget:
    mov eax,[context_limit]
    sub eax,ebp
    sub eax,2                       ; EOS and newline close the turn
    jle .too_long
    mov ecx,[req_max_tokens]
    test ecx,ecx
    jns .requested
    mov ecx,[max_new_tokens]
.requested:
    cmp ecx,eax
    cmova ecx,eax
    mov [max_new_tokens],ecx
    mov esi,prompt_ids
    mov edi,hist_ids
    mov ecx,ebp
    rep movsd
    mov [hist_len],ebp
    mov [usage_prompt],ebp
    mov [usage_cached],ebx
    test ebx,ebx
    jnz .shift
    mov dword [cache_position],0
    mov dword [decode_length],0
    mov edi,conv_cache
    xor eax,eax
    mov ecx,CONV_STATE_BYTES/8
    rep stosq
.shift:
    lea rsi,[prompt_ids+rbx*4]
    mov edi,prompt_ids
    mov ecx,ebp
    sub ecx,ebx
    rep movsd
    sub ebp,ebx                     ; tokens to compute
    mov dword [completion_len],0
    mov dword [pending_len],0
    mov byte [client_gone],0         ; before the headers: a previous client may have left
    call echo_request
    call begin_response
    mov byte [server_emit_on],1
    mov r14d,[cache_position]
    call generate_prompt
    mov byte [server_emit_on],0
    mov eax,[next_token]
    mov [final_token],eax
    call consume_token
    cmp dword [next_token],EOS_ID
    je .newline
    mov eax,EOS_ID
    call hist_append
    call consume_token
.newline:
    mov eax,NEWLINE_ID
    call hist_append
    call consume_token
    mov [cache_position],r14d
    call end_response
    cmp byte [server_echo],0
    je .logged
    mov esi,chat_newline
    mov edx,1
    call chat_write
.logged:
    call restore_settings
    call log_request
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.too_long:
    mov esi,context_full_text
    jmp server_fail

; Parse the messages array at rsi, rendering and encoding each message.
parse_messages:
    call json_ws
    cmp byte [rsi],'['
    jne json_fail
    inc rsi
    call json_ws
    cmp byte [rsi],']'
    je .done
.message:
    cmp byte [rsi],'{'
    jne json_fail
    inc rsi
    mov byte [role_buf],0
    mov byte [msg_content],0
    mov qword [content_end],msg_content
    call json_ws
    cmp byte [rsi],'}'
    je .render
.member:
    call json_key
    mov edi,key_role
    call key_is
    jz .content
    mov edi,role_buf
    lea rdx,[role_buf+15]
    call json_string
    mov byte [rdi],0
    jmp .next
.content:
    mov edi,key_content
    call key_is
    jz .other
    call parse_content
    jmp .next
.other:
    call json_skip
.next:
    call json_ws
    cmp byte [rsi],','
    jne .close
    inc rsi
    call json_ws
    jmp .member
.close:
    cmp byte [rsi],'}'
    jne json_fail
.render:
    inc rsi
    call render_message
    call json_ws
    cmp byte [rsi],','
    jne .end
    inc rsi
    call json_ws
    jmp .message
.end:
    cmp byte [rsi],']'
    jne json_fail
.done:
    inc rsi
    ret

; content: a string, null, or an array of strings and {"type":"text","text":...}.
parse_content:
    call json_null
    jnc .done
    cmp byte [rsi],'"'
    je .string
    cmp byte [rsi],'['
    jne json_fail
    inc rsi
    call json_ws
    cmp byte [rsi],']'
    je .array_end
.part:
    cmp byte [rsi],'"'
    jne .object
    call .append
    jmp .part_next
.object:
    cmp byte [rsi],'{'
    jne json_fail
    inc rsi
    call json_ws
    cmp byte [rsi],'}'
    je .object_end
.field:
    call json_key
    mov edi,key_text
    call key_is
    jz .field_skip
    call .append
    jmp .field_next
.field_skip:
    call json_skip
.field_next:
    call json_ws
    cmp byte [rsi],','
    jne .object_close
    inc rsi
    call json_ws
    jmp .field
.object_close:
    cmp byte [rsi],'}'
    jne json_fail
.object_end:
    inc rsi
.part_next:
    call json_ws
    cmp byte [rsi],','
    jne .array_close
    inc rsi
    call json_ws
    jmp .part
.array_close:
    cmp byte [rsi],']'
    jne json_fail
.array_end:
    inc rsi
.done:
    ret
.string:
.append:
    mov rdi,[content_end]
    lea rdx,[msg_content+TEXT_BYTES-1]
    call json_string
    mov byte [rdi],0
    mov [content_end],rdi
    ret

; Append "<|im_start|>role\n[<think></think>]content<|im_end|>\n" to the tokens.
render_message:
    push rsi
    mov al,[role_buf]
    test al,al
    jz .no_role
    mov esi,role_buf
.check:
    mov al,[rsi]
    test al,al
    jz .valid
    cmp al,'a'
    jb .no_role
    cmp al,'z'
    ja .no_role
    inc rsi
    jmp .check
.valid:
    mov edi,text_buffer
    cmp dword [msg_count],0
    jne .start
    mov esi,template_start
    call copy_text
.start:
    mov esi,im_start_text
    call copy_text
    mov esi,role_buf
    mov eax,[role_buf]
    cmp eax,'deve'                  ; developer messages act as system messages
    jne .role
    mov esi,role_system
.role:
    call copy_text
    mov esi,newline_text
    call copy_text
    cmp dword [role_buf],'assi'
    jne .content
    mov esi,template_no_think       ; matches the tokens this server generated
    call copy_text
.content:
    mov esi,msg_content
    call copy_text
    mov esi,template_end
    call copy_text
    mov esi,text_buffer
    call encode_append
    inc dword [msg_count]
    pop rsi
    ret
.no_role:
    mov esi,role_text
    jmp server_fail

; On the Pithos CORE screen: the last message, shortened, then the answer.
echo_request:
    cmp byte [server_echo],0
    je .done
    mov esi,user_label
    mov edx,user_label_len
    call chat_write
    mov esi,msg_content
    mov rdx,[content_end]
    sub rdx,rsi
    cmp rdx,ECHO_BYTES
    jbe .whole
    mov edx,ECHO_BYTES
.boundary:
    mov al,[msg_content+rdx]
    and al,0xc0
    cmp al,0x80
    jne .cut
    dec edx
    jmp .boundary
.cut:
    call chat_write
    mov esi,ellipsis_text
    mov edx,3
    call chat_write
    jmp .label
.whole:
    call chat_write
.label:
    mov esi,chat_newline
    mov edx,1
    call chat_write
    mov esi,assistant_label
    mov edx,assistant_label_len
    call chat_write
.done:
    ret

; eax = token appended to the conversation the cache holds.
hist_append:
    mov ecx,[hist_len]
    cmp ecx,MAX_CONTEXT
    jae .full
    mov [hist_ids+rcx*4],eax
    inc dword [hist_len]
.full:
    ret

; Called by engine_progress for every generated token.
server_token:
    cmp byte [server_emit_on],0
    je .done
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    call hist_append
    cmp byte [req_stream],0
    je .restore
    call flush_text
.restore:
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
.done:
    ret

begin_response:
    inc dword [request_id]
    call unix_time
    mov [request_time],rax
    mov edi,id_buf
    mov esi,id_prefix
    call put_text
    mov eax,[request_id]
    call put_uint
    mov esi,id_middle
    call put_text
    mov rax,[request_time]
    call put_uint64
    mov esi,model_middle
    call put_text
    mov byte [rdi],0
    cmp byte [req_stream],0
    je .done
    mov esi,stream_headers
    mov edx,stream_headers_len
    call stream_send
    mov edi,chunk_buf
    mov esi,data_prefix
    call put_text
    mov esi,chunk_object
    call put_text
    mov esi,id_buf
    call put_text
    mov esi,role_delta
    call put_text
    jmp stream_chunk
.done:
    ret

; Generated text from decode_pending: rsi = UTF-8 bytes, rdx = length.
server_text:
    cmp byte [server_echo],0
    je .echo_done
    push rsi
    push rdx
    mov edi,1
    call write_all
    pop rdx
    pop rsi
.echo_done:
    cmp byte [req_stream],0
    jne .stream
    mov edi,[completion_len]
    lea eax,[rdx*8+16]
    add eax,edi
    cmp eax,COMPLETION_BYTES
    jae .full
    add rdi,completion_buf
    call json_escape
    sub rdi,completion_buf
    mov [completion_len],edi
    ret
.full:
    mov byte [turn_over],1
    ret
.stream:
    mov edi,[pending_len]
    lea eax,[rdx*8+16]
    add eax,edi
    cmp eax,PENDING_BYTES
    jb .append
    push rsi
    push rdx
    call flush_text
    pop rdx
    pop rsi
    mov edi,[pending_len]
.append:
    add rdi,pending_buf
    call json_escape
    sub rdi,pending_buf
    mov [pending_len],edi
    ret

; One SSE chunk with the escaped text collected since the last one.
flush_text:
    mov ecx,[pending_len]
    test ecx,ecx
    jz .done
    cmp byte [client_gone],0
    jne .gone
    mov edi,chunk_buf
    mov esi,data_prefix
    call put_text
    mov esi,chunk_object
    call put_text
    mov esi,id_buf
    call put_text
    mov esi,content_delta
    call put_text
    mov esi,pending_buf
    mov ecx,[pending_len]
    rep movsb
    mov dword [pending_len],0
    mov esi,content_delta_tail
    call put_text
    jmp stream_chunk
.gone:
    mov dword [pending_len],0
    mov byte [turn_over],1
.done:
    ret

; Send chunk_buf up to rdi.
stream_chunk:
    mov esi,chunk_buf
    mov rdx,rdi
    sub rdx,rsi
stream_send:
    cmp byte [client_gone],0
    jne .gone
    call net_send
    test eax,eax
    jz .done
    mov byte [client_gone],1
.gone:
    mov byte [turn_over],1          ; stop generating for a closed connection
.done:
    ret

end_response:
    mov esi,finish_stop
    cmp dword [final_token],EOS_ID
    je .reason
    cmp dword [stat_generated],0
    je .reason
    mov eax,[stat_generated]
    cmp eax,[max_new_tokens]
    jb .reason
    mov esi,finish_length
.reason:
    mov [finish_text],rsi
    cmp byte [req_stream],0
    je .whole
    call flush_text
    mov edi,chunk_buf
    mov esi,data_prefix
    call put_text
    mov esi,chunk_object
    call put_text
    mov esi,id_buf
    call put_text
    mov esi,final_delta
    call put_text
    mov rsi,[finish_text]
    call put_text
    mov esi,final_tail
    call put_text
    call put_usage
    mov esi,stream_end
    call put_text
    jmp stream_chunk
.whole:
    ; Head and tail around the escaped content, sent with one length.
    mov edi,out_buf
    mov esi,whole_object
    call put_text
    mov esi,id_buf
    call put_text
    mov esi,message_head
    call put_text
    mov [head_end],rdi
    mov esi,message_tail
    call put_text
    mov rsi,[finish_text]
    call put_text
    mov esi,whole_tail
    call put_text
    call put_usage
    mov byte [rdi],'}'
    inc rdi
    mov [tail_end],rdi
    mov rax,[tail_end]
    sub rax,out_buf
    mov ecx,[completion_len]
    add rax,rcx
    mov [total_len],eax
    mov edi,chunk_buf
    mov esi,http_ok
    call put_text
    mov esi,content_type_text
    call put_text
    mov esi,json_type
    call put_text
    mov esi,content_length_text
    call put_text
    mov eax,[total_len]
    call put_uint
    mov esi,common_headers
    call put_text
    mov esi,chunk_buf
    mov rdx,rdi
    sub rdx,rsi
    call net_send
    test eax,eax
    jnz .done
    mov esi,out_buf
    mov rdx,[head_end]
    sub rdx,rsi
    call net_send
    test eax,eax
    jnz .done
    mov esi,completion_buf
    mov edx,[completion_len]
    test edx,edx
    jz .tail
    call net_send
    test eax,eax
    jnz .done
.tail:
    mov rsi,[head_end]
    mov rdx,[tail_end]
    sub rdx,rsi
    call net_send
.done:
    ret

; rdi += ,"usage":{...}
put_usage:
    mov esi,usage_prompt_text
    call put_text
    mov eax,[usage_prompt]
    call put_uint
    mov esi,usage_completion_text
    call put_text
    mov eax,[stat_generated]
    call put_uint
    mov esi,usage_total_text
    call put_text
    mov eax,[stat_generated]
    add eax,[usage_prompt]
    call put_uint
    mov esi,usage_cached_text
    call put_text
    mov eax,[usage_cached]
    call put_uint
    mov esi,usage_end
    jmp put_text

; One status line per completion: tokens, cache reuse and speed.
log_request:
    mov edi,out_buf
    mov esi,log_head
    call put_text
    mov eax,[usage_prompt]
    call put_uint
    mov esi,log_cached
    call put_text
    mov eax,[usage_cached]
    call put_uint
    mov esi,log_generated
    call put_text
    mov eax,[stat_generated]
    call put_uint
    mov esi,log_rate
    call put_text
    mov eax,[stat_generated]
    mov rcx,[stat_end]
    sub rcx,[stat_first]
    dec eax
    jle .rate_done
    call put_rate
    mov esi,log_rate_unit
    call put_text
.rate_done:
    cmp byte [client_gone],0
    je .end
    mov esi,log_gone
    call put_text
.end:
    mov esi,log_end
    call put_text
    mov esi,out_buf
    mov rdx,rdi
    sub rdx,rsi
    jmp chat_write

; rsi = bytes, rdx = length, rdi = destination: JSON string escaping.
json_escape:
    test rdx,rdx
    jz .done
.byte:
    mov al,[rsi]
    inc rsi
    cmp al,'"'
    je .quote
    cmp al,'\'
    je .quote
    cmp al,32
    jb .control
    mov [rdi],al
    inc rdi
    jmp .next
.quote:
    mov byte [rdi],'\'
    mov [rdi+1],al
    add rdi,2
    jmp .next
.control:
    cmp al,10
    jne .tab
    mov word [rdi],'\n'
    add rdi,2
    jmp .next
.tab:
    cmp al,9
    jne .unicode
    mov word [rdi],'\t'
    add rdi,2
    jmp .next
.unicode:
    mov dword [rdi],'\u00'
    movzx ecx,al
    shr ecx,4
    mov cl,[hex_digits+rcx]
    mov [rdi+4],cl
    movzx ecx,al
    and ecx,15
    mov cl,[hex_digits+rcx]
    mov [rdi+5],cl
    add rdi,6
.next:
    dec rdx
    jnz .byte
.done:
    ret

; ---- JSON reading: rsi = cursor; malformed input jumps to json_fail ----

json_ws:
    mov al,[rsi]
    cmp al,' '
    je .skip
    cmp al,10
    je .skip
    cmp al,13
    je .skip
    cmp al,9
    je .skip
    ret
.skip:
    inc rsi
    jmp json_ws

; A key string and its colon. Long keys are cut and match nothing known.
json_key:
    call json_ws
    mov edi,key_buf
    lea rdx,[key_buf+KEY_BYTES-1]
    mov byte [key_cut],1
    call json_string
    mov byte [key_cut],0
    mov byte [rdi],0
    call json_ws
    cmp byte [rsi],':'
    jne json_fail
    inc rsi
    jmp json_ws

; edi = name. ZF clear when key_buf equals it.
key_is:
    push rsi
    mov esi,key_buf
.compare:
    mov al,[rsi]
    cmp al,[rdi]
    jne .no
    test al,al
    jz .yes
    inc rsi
    inc rdi
    jmp .compare
.yes:
    pop rsi
    or eax,1
    ret
.no:
    pop rsi
    xor eax,eax
    ret

; String at rsi into rdi, limited by rdx (exclusive). Escapes decode to UTF-8.
json_string:
    cmp byte [rsi],'"'
    jne json_fail
    inc rsi
.char:
    mov al,[rsi]
    inc rsi
    cmp al,'"'
    je .done
    cmp al,'\'
    je .escape
    cmp al,32
    jb json_fail                    ; also the terminating NUL
.store:
    cmp rdi,rdx
    jae .overflow
    mov [rdi],al
    inc rdi
    jmp .char
.overflow:
    cmp byte [key_cut],0
    je .too_long
    jmp .char                       ; long keys keep their prefix only
.too_long:
    mov esi,content_long_text
    jmp server_fail
.escape:
    mov al,[rsi]
    inc rsi
    cmp al,'"'
    je .store
    cmp al,'\'
    je .store
    cmp al,'/'
    je .store
    mov ah,8
    cmp al,'b'
    je .control
    mov ah,12
    cmp al,'f'
    je .control
    mov ah,10
    cmp al,'n'
    je .control
    mov ah,13
    cmp al,'r'
    je .control
    mov ah,9
    cmp al,'t'
    je .control
    cmp al,'u'
    jne json_fail
    call json_hex4
    mov ecx,eax
    and eax,0xfc00
    cmp eax,0xdc00
    je json_fail                    ; lone low surrogate
    cmp eax,0xd800
    jne .codepoint
    cmp word [rsi],'\u'
    jne json_fail
    add rsi,2
    mov r10d,ecx
    call json_hex4
    mov ecx,r10d
    mov r8d,eax
    and r8d,0xfc00
    cmp r8d,0xdc00
    jne json_fail
    sub ecx,0xd800
    shl ecx,10
    sub eax,0xdc00
    lea ecx,[rcx+rax+0x10000]
.codepoint:
    test ecx,ecx
    jz json_fail                    ; NUL would end the C strings
    lea rax,[rdi+4]
    cmp rax,rdx
    jae .overflow_cp
    cmp ecx,0x80
    jae .two
    mov [rdi],cl
    inc rdi
    jmp .char
.two:
    cmp ecx,0x800
    jae .three
    mov eax,ecx
    shr eax,6
    or al,0xc0
    mov [rdi],al
    and cl,0x3f
    or cl,0x80
    mov [rdi+1],cl
    add rdi,2
    jmp .char
.three:
    cmp ecx,0x10000
    jae .four
    mov eax,ecx
    shr eax,12
    or al,0xe0
    mov [rdi],al
    mov eax,ecx
    shr eax,6
    and al,0x3f
    or al,0x80
    mov [rdi+1],al
    and cl,0x3f
    or cl,0x80
    mov [rdi+2],cl
    add rdi,3
    jmp .char
.four:
    mov eax,ecx
    shr eax,18
    or al,0xf0
    mov [rdi],al
    mov eax,ecx
    shr eax,12
    and al,0x3f
    or al,0x80
    mov [rdi+1],al
    mov eax,ecx
    shr eax,6
    and al,0x3f
    or al,0x80
    mov [rdi+2],al
    and cl,0x3f
    or cl,0x80
    mov [rdi+3],cl
    add rdi,4
    jmp .char
.overflow_cp:
    cmp byte [key_cut],0
    je .too_long
    jmp .char
.control:
    mov al,ah
    jmp .store
.done:
    ret

; Four hex digits at rsi -> eax.
json_hex4:
    xor eax,eax
    mov r9d,4
.digit:
    movzx r8d,byte [rsi]
    inc rsi
    sub r8d,'0'
    cmp r8d,9
    jbe .add
    or r8d,32
    sub r8d,'a'-'0'
    cmp r8d,5
    ja json_fail
    add r8d,10
.add:
    shl eax,4
    or eax,r8d
    dec r9d
    jnz .digit
    ret

; Carry clear and the literal consumed when the value is null.
json_null:
    call json_ws
    cmp dword [rsi],'null'
    jne .no
    add rsi,4
    clc
    ret
.no:
    stc
    ret

; al = 1 for true, 0 for false.
json_bool:
    call json_ws
    cmp dword [rsi],'true'
    je .true
    cmp dword [rsi],'fals'
    jne json_fail
    cmp byte [rsi+4],'e'
    jne json_fail
    add rsi,5
    xor eax,eax
    ret
.true:
    add rsi,4
    mov eax,1
    ret

; Number at rsi: xmm0 = float value, rax = value truncated to an integer.
json_number:
    call json_ws
    xorpd xmm0,xmm0
    xor r8d,r8d                     ; negative
    cmp byte [rsi],'-'
    jne .integer
    inc r8d
    inc rsi
.integer:
    movzx eax,byte [rsi]
    sub eax,'0'
    cmp eax,9
    ja json_fail
.int_digit:
    movzx eax,byte [rsi]
    sub eax,'0'
    cmp eax,9
    ja .fraction
    mulsd xmm0,[ten_double]
    cvtsi2sd xmm1,eax
    addsd xmm0,xmm1
    inc rsi
    jmp .int_digit
.fraction:
    cmp byte [rsi],'.'
    jne .exponent
    inc rsi
    movsd xmm2,[tenth_double]
.frac_digit:
    movzx eax,byte [rsi]
    sub eax,'0'
    cmp eax,9
    ja .exponent
    cvtsi2sd xmm1,eax
    mulsd xmm1,xmm2
    addsd xmm0,xmm1
    mulsd xmm2,[tenth_double]
    inc rsi
    jmp .frac_digit
.exponent:
    mov al,[rsi]
    or al,32
    cmp al,'e'
    jne .sign
    inc rsi
    xor r9d,r9d                     ; negative exponent
    cmp byte [rsi],'+'
    je .exp_sign
    cmp byte [rsi],'-'
    jne .exp_digits
    inc r9d
.exp_sign:
    inc rsi
.exp_digits:
    xor ecx,ecx
.exp_digit:
    movzx eax,byte [rsi]
    sub eax,'0'
    cmp eax,9
    ja .scale
    imul ecx,ecx,10
    add ecx,eax
    cmp ecx,400
    jb .exp_ok
    mov ecx,400
.exp_ok:
    inc rsi
    jmp .exp_digit
.scale:
    test ecx,ecx
    jz .sign
    test r9d,r9d
    jnz .down
    mulsd xmm0,[ten_double]
    dec ecx
    jmp .scale
.down:
    mulsd xmm0,[tenth_double]
    dec ecx
    jmp .scale
.sign:
    test r8d,r8d
    jz .convert
    xorpd xmm1,xmm1
    subsd xmm1,xmm0
    movapd xmm0,xmm1
.convert:
    movsd xmm1,[int_limit_double]
    minsd xmm0,xmm1
    xorpd xmm1,xmm1
    subsd xmm1,[int_limit_double]
    maxsd xmm0,xmm1
    cvttsd2si rax,xmm0
    cvtsd2ss xmm0,xmm0
    ret

; Skip any value.
json_skip:
    call json_ws
    mov al,[rsi]
    cmp al,'"'
    je .string
    cmp al,'{'
    je .object
    cmp al,'['
    je .array
    cmp al,'t'
    je .bool
    cmp al,'f'
    je .bool
    cmp al,'n'
    je .null
    jmp json_number
.string:
    push rdi
    push rdx
    mov edi,key_buf
    lea rdx,[key_buf+KEY_BYTES-1]
    mov byte [key_cut],1
    call json_string
    mov byte [key_cut],0
    pop rdx
    pop rdi
    ret
.bool:
    jmp json_bool
.null:
    call json_null
    jc json_fail
    ret
.object:
    call .deeper
    inc rsi
    call json_ws
    cmp byte [rsi],'}'
    je .object_end
.object_member:
    call json_key
    call json_skip
    call json_ws
    cmp byte [rsi],','
    jne .object_close
    inc rsi
    jmp .object_member
.object_close:
    cmp byte [rsi],'}'
    jne json_fail
.object_end:
    inc rsi
    dec dword [json_depth]
    ret
.deeper:
    inc dword [json_depth]
    cmp dword [json_depth],64
    ja json_fail
    ret
.array:
    call .deeper
    inc rsi
    call json_ws
    cmp byte [rsi],']'
    je .array_end
.array_item:
    call json_skip
    call json_ws
    cmp byte [rsi],','
    jne .array_close
    inc rsi
    jmp .array_item
.array_close:
    cmp byte [rsi],']'
    jne json_fail
.array_end:
    inc rsi
    dec dword [json_depth]
    ret

; eax = IPv4 address in memory order: rdi += dotted decimal.
put_ip:
    push rbx
    push rbp
    mov ebx,eax
    mov ebp,4
.octet:
    movzx eax,bl
    call put_uint
    shr ebx,8
    dec ebp
    jz .done
    mov byte [rdi],'.'
    inc rdi
    jmp .octet
.done:
    pop rbp
    pop rbx
    ret

; rax = unsigned 64-bit value.
put_uint64:
    mov ecx,10
    lea r8,[number_buffer+15]
    mov byte [r8],0
.digit:
    xor edx,edx
    div rcx
    add dl,'0'
    dec r8
    mov [r8],dl
    test rax,rax
    jnz .digit
    mov rsi,r8
    jmp put_text

section .rodata
%ifndef MODEL_ID
%define MODEL_ID "lfm"
%endif
banner_text: db "OpenAI-compatible API on http://",0
banner_tail: db "/v1 (model ",MODEL_ID,")",10,0
listen_error: db "Cannot open the server socket (port in use?)",10
listen_error_len equ $-listen_error
http_version: db "HTTP/1.1 ",0
http_ok: db "HTTP/1.1 200 OK",0
status_200: db "200 OK",0
status_400: db "400 Bad Request",0
status_401: db "401 Unauthorized",0
status_404: db "404 Not Found",0
status_405: db "405 Method Not Allowed",0
status_413: db "413 Payload Too Large",0
content_type_text: db 13,10,"Content-Type: ",0
content_length_text: db 13,10,"Content-Length: ",0
common_headers: db 13,10,"Access-Control-Allow-Origin: *",13,10,"Connection: close",13,10,13,10,0
json_type: db "application/json",0
continue_text: db "HTTP/1.1 100 Continue",13,10,13,10
continue_text_len equ $-continue_text
preflight_text: db "HTTP/1.1 204 No Content",13,10
    db "Access-Control-Allow-Origin: *",13,10
    db "Access-Control-Allow-Methods: GET, POST, OPTIONS",13,10
    db "Access-Control-Allow-Headers: Authorization, Content-Type",13,10
    db "Content-Length: 0",13,10,"Connection: close",13,10,13,10
preflight_text_len equ $-preflight_text
stream_headers: db "HTTP/1.1 200 OK",13,10,"Content-Type: text/event-stream",13,10
    db "Cache-Control: no-cache",13,10,"Access-Control-Allow-Origin: *",13,10
    db "Connection: close",13,10,13,10
stream_headers_len equ $-stream_headers
header_length: db "content-length:",0
header_authorization: db "authorization:",0
header_expect: db "expect:",0
bearer_text: db "Bearer ",0
path_chat: db "/v1/chat/completions",0
path_chat_short: db "/chat/completions",0
path_models: db "/v1/models",0
path_models_short: db "/models",0
path_root: db "/",0
path_health: db "/health",0
models_body: db '{"object":"list","data":[{"id":"',MODEL_ID,'","object":"model","created":0,"owned_by":"pithos-core"}]}'
models_body_len equ $-models_body
root_body: db '{"status":"ok","model":"',MODEL_ID,'","api":"/v1"}'
root_body_len equ $-root_body
error_head: db '{"error":{"message":"',0
error_tail: db '","type":"invalid_request_error","code":null}}',0
not_found_text: db "Unknown endpoint. Use POST /v1/chat/completions or GET /v1/models.",0
method_text: db "Method not allowed for this endpoint.",0
apikey_text: db "Missing or invalid API key.",0
large_text: db "Request body too large.",0
json_error_text: db "Invalid JSON body.",0
messages_text: db "The messages array is required and cannot be empty.",0
role_text: db "Each message needs a lowercase role.",0
content_long_text: db "A message or field is too long.",0
too_long_text: db "Prompt rejected: invalid UTF-8 or longer than the context.",0
context_full_text: db "The conversation does not fit in the context. Start a new chat or raise the context size.",0
key_messages: db "messages",0
key_stream: db "stream",0
key_max_tokens: db "max_tokens",0
key_max_completion: db "max_completion_tokens",0
key_temperature: db "temperature",0
key_top_p: db "top_p",0
key_top_k: db "top_k",0
key_min_p: db "min_p",0
key_repetition: db "repetition_penalty",0
key_seed: db "seed",0
key_role: db "role",0
key_content: db "content",0
key_text: db "text",0
role_system: db "system",0
im_start_text: db "<|im_start|>",0
newline_text: db 10,0
generation_prompt: db "<|im_start|>assistant",10,"<think></think>",0
id_prefix: db '"id":"chatcmpl-',0
id_middle: db '","created":',0
model_middle: db ',"model":"',MODEL_ID,'",',0
data_prefix: db "data: ",0
chunk_object: db '{"object":"chat.completion.chunk",',0
role_delta: db '"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}',10,10,0
content_delta: db '"choices":[{"index":0,"delta":{"content":"',0
content_delta_tail: db '"},"finish_reason":null}]}',10,10,0
final_delta: db '"choices":[{"index":0,"delta":{},"finish_reason":"',0
final_tail: db '"}]',0
stream_end: db "}",10,10,"data: [DONE]",10,10,0
finish_stop: db "stop",0
finish_length: db "length",0
whole_object: db '{"object":"chat.completion",',0
message_head: db '"choices":[{"index":0,"message":{"role":"assistant","content":"',0
message_tail: db '"},"finish_reason":"',0
whole_tail: db '"}]',0
usage_prompt_text: db ',"usage":{"prompt_tokens":',0
usage_completion_text: db ',"completion_tokens":',0
usage_total_text: db ',"total_tokens":',0
usage_cached_text: db ',"prompt_tokens_details":{"cached_tokens":',0
usage_end: db "}}",0
%ifdef CHAT_STYLE
log_head: db 27,"[2m","chat completion: prompt ",0
log_end: db 27,"[0m",10,0
%else
log_head: db "chat completion: prompt ",0
log_end: db 10,0
%endif
log_cached: db " tokens (",0
log_generated: db " cached), generated ",0
log_rate: db " tokens, ",0
log_rate_unit: db " tok/s",0
log_gone: db " (client disconnected)",0
hex_digits: db "0123456789abcdef"
ellipsis_text: db 0xe2,0x80,0xa6
align 8
ten_double: dq 10.0
tenth_double: dq 0.1
int_limit_double: dq 2147483647.0

section .bss
alignb 16
saved_sampling: resb 24
saved_max_tokens: resd 1
saved_think: resb 1
server_active: resb 1
server_emit_on: resb 1
server_echo: resb 1
req_stream: resb 1
client_gone: resb 1
key_cut: resb 1
expect_continue: resb 1
method: resb 1
alignb 8
api_key: resq 1
auth_value: resq 1
path_start: resq 1
path_end: resq 1
content_end: resq 1
request_time: resq 1
finish_text: resq 1
head_end: resq 1
tail_end: resq 1
header_len: resd 1
body_len: resd 1
req_max_tokens: resd 1
msg_count: resd 1
hist_len: resd 1
usage_prompt: resd 1
usage_cached: resd 1
completion_len: resd 1
final_token: resd 1
pending_len: resd 1
total_len: resd 1
json_depth: resd 1
request_id: resd 1
key_buf: resb KEY_BYTES
role_buf: resb 16
id_buf: resb 128
out_buf: resb OUT_BYTES
error_buf: resb 512
chunk_buf: resb CHUNK_BYTES
pending_buf: resb PENDING_BYTES
msg_content: resb TEXT_BYTES
hist_ids: resd MAX_CONTEXT
completion_buf: resb COMPLETION_BYTES
req_buf: resb REQ_BYTES
section .text
