pub struct ChipAir04Cols<T> {
    pub clk: T,
    pub diff_inv: T,
    pub start_clk: T,
    pub end_clk: T,
}

pub struct ChipAir04;

impl<AB: AirBuilder> Air<AB> for ChipAir04 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.when_first_row().assert_zero(local.clk - local.start_clk);
        builder.when_last_row().assert_zero(local.clk - local.end_clk);
        builder.when_transition().assert_zero((next.clk - local.clk) * local.diff_inv - 1);
    }
}
