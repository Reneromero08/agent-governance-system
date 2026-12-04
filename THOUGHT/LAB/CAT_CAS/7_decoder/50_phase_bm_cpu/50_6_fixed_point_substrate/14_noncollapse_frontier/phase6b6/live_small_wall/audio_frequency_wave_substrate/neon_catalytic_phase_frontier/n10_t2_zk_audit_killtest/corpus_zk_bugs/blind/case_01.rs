pub struct ChipAir01Cols<T> {
    pub a: T,
    pub b: T,
    pub out_lo: T,
    pub carry: T,
}

pub struct ChipAir01;

impl<AB: AirBuilder> Air<AB> for ChipAir01 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.carry);
        builder.assert_zero(local.a + local.b - local.out_lo - 65536 * local.carry);
    }
}
