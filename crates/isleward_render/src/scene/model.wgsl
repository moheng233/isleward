fn shade_model(normal: vec3f, albedo: vec3f) -> vec4f {
    let n = normalize(normal);
    let key = max(dot(n, normalize(vec3f(-0.36, -0.62, 0.82))), 0.0);
    let fill = max(dot(n, normalize(vec3f(0.82, 0.4, 0.38))), 0.0);
    let diffuse = vec3f(0.36, 0.39, 0.43) + key * vec3f(0.79, 0.75, 0.7) + fill * vec3f(0.27, 0.29, 0.33);
    return vec4f(albedo * diffuse, 1.0);
}
