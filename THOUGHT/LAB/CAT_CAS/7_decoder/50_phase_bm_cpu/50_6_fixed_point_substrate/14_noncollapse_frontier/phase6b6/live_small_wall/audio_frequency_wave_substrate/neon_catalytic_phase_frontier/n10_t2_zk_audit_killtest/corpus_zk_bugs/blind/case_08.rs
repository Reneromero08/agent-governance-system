pub struct ChipAir08Cols<T> {
    pub is_real: T,
    pub s_add: T,
    pub s_mul: T,
    pub op_tag: T,
    pub a: T,
    pub b: T,
    pub res: T,
    pub tbl_tag: T,
    pub tbl_a: T,
    pub tbl_b: T,
    pub tbl_res: T,
    pub recv_mult: T,
}

pub struct ChipAir08;

impl<AB: AirBuilder> Air<AB> for ChipAir08 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.is_real);
        builder.assert_bool(local.s_add);
        builder.assert_bool(local.s_mul);
        builder.assert_zero(local.s_add + local.s_mul - 1);
        builder.assert_zero(local.s_add * (local.a + local.b - local.res));
        builder.assert_zero(local.s_mul * (local.a * local.b - local.res));
        builder.assert_zero(local.op_tag - local.s_mul);

        builder.send("alu_bus", [local.op_tag, local.a, local.b, local.res], local.is_real);
        builder.receive("alu_bus", [local.tbl_tag, local.tbl_a, local.tbl_b, local.tbl_res], local.recv_mult);
    }
}
