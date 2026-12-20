define OakTree: Part {
    config seed: UInt = 73;
    config height: Length = 5.4m;
    config crownWidth: Length = 4.8m;
    config trunkDiameter: Length = 460mm;
    config yaw: Angle = 12deg;
    @project config foliage: Color = #85ba4b;
    @project config bark: Color = #945836;

    use TreeShape(
        seed: seed,
        height: height,
        crownWidth: crownWidth,
        trunkDiameter: trunkDiameter,
        yaw: yaw,
    ) as tree;
    use TreeCollision(geometry: tree.geometry);

    render {
        use TreeRendering(
            geometry: tree.geometry,
            foliageColor: foliage,
            barkColor: bark,
        );
    }
}
