pub struct ChipAir20Cols<T> {
    pub is_real: T,
    pub inp: T,
    pub sq_val: T,
    pub total: T,
    pub cnt: T,
    pub target_cnt: T,
}

pub struct ChipAir20;

impl<AB: AirBuilder> Air<AB> for ChipAir20 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.is_real);
        builder.when_first_row().assert_zero(local.total);
        builder.when_first_row().assert_zero(local.cnt);

        builder.assert_zero(local.is_real * (local.sq_val - local.inp * local.inp));

        builder.when_transition().assert_zero((1 - local.is_real) * next.is_real);
        builder.when_transition().assert_zero(next.cnt - local.cnt - local.is_real);
        builder.when_transition().assert_zero(next.total - local.total - local.sq_val);

        builder.when_last_row().assert_zero(local.cnt - local.target_cnt);
    }
}
