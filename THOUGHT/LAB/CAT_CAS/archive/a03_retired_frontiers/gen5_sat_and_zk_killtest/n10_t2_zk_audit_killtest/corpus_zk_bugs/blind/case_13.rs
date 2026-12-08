pub struct ChipAir13Cols<T> {
    pub is_real: T,
    pub x: T,
    pub send_mult: T,
    pub tbl_val: T,
    pub recv_mult: T,
}

pub struct ChipAir13;

impl<AB: AirBuilder> Air<AB> for ChipAir13 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.is_real);
        builder.assert_zero(local.is_real * (local.x - 2) * (local.x - 999));
        builder.assert_zero(local.send_mult - local.is_real);
        builder.when_transition().assert_zero(local.is_real * next.is_real * (next.x - local.x));

        builder.send("range_bus", [local.x], local.send_mult);
        builder.receive("range_bus", [local.tbl_val], local.recv_mult);
    }
}
