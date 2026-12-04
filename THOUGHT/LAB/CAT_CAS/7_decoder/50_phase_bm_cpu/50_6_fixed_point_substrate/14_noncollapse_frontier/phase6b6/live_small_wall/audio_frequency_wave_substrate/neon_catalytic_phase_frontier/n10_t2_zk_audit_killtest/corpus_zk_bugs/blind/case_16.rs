pub struct ChipAir16Cols<T> {
    pub is_real: T,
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

pub struct ChipAir16;

impl<AB: AirBuilder> Air<AB> for ChipAir16 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.is_real);
        builder.send("alu_bus", [local.a, local.b, local.res], local.is_real);
        builder.receive("alu_bus", [local.tbl_a, local.tbl_b, local.tbl_res], local.recv_mult);
    }
}
