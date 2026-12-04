pub struct ChipAir18Cols<T> {
    pub s_add: T,
    pub s_mul: T,
    pub a: T,
    pub b: T,
    pub c: T,
}

pub struct ChipAir18;

impl<AB: AirBuilder> Air<AB> for ChipAir18 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.s_add);
        builder.assert_bool(local.s_mul);
        builder.assert_zero(local.s_add + local.s_mul - 1);
        builder.assert_zero(local.s_add * (local.a + local.b - local.c));
    }
}
