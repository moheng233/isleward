@fragment fn fs(in: Proxy, @builtin(front_facing) front: bool) -> Output {
    if front==(in.back!=0u) { discard; }
    // 调试标签和法线是常量，不解释为体素身份。使用原 VS 选择的代理面光栅深度；
    // 保留 @builtin(frag_depth) 写回，故不是 early-Z/硬件带宽的独立基准。
    return Output(vec4i(0,0,0,0x10100),vec4f(0.,0.,1.,0.),in.position.z);
}
