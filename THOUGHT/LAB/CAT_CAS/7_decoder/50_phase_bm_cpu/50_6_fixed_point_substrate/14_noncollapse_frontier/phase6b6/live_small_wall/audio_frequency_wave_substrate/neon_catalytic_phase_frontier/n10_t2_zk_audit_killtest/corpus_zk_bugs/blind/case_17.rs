pub struct ChipAir17Cols<T> {
    pub is_real: T,
    pub val: T,
    pub cnt: T,
    pub acc: T,
    pub target_cnt: T,
}

pub struct ChipAir17;

impl<AB: AirBuilder> Air<AB> for ChipAir17 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.is_real);
        builder.when_first_row().assert_zero(local.acc);
        builder.when_first_row().assert_zero(local.cnt);

        builder.when_transition().assert_zero((1 - local.is_real) * next.is_real);
        builder.when_transition().assert_zero(next.cnt - local.cnt - local.is_real);
        builder.when_transition().assert_zero(next.acc - local.acc - local.is_real * local.val);

        builder.when_last_row().assert_zero(local.cnt - local.target_cnt);
    }
}
