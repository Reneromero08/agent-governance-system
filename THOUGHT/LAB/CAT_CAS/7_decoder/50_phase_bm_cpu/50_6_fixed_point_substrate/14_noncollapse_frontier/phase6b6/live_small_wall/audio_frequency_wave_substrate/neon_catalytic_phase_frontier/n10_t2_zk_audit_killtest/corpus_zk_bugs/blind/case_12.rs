pub struct ChipAir12Cols<T> {
    pub clk: T,
    pub b0: T,
    pub b1: T,
    pub b2: T,
    pub b3: T,
    pub start_clk: T,
    pub end_clk: T,
}

pub struct ChipAir12;

impl<AB: AirBuilder> Air<AB> for ChipAir12 {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let next = main.row_slice(1);

        builder.assert_bool(local.b0);
        builder.assert_bool(local.b1);
        builder.assert_bool(local.b2);
        builder.assert_bool(local.b3);

        builder.when_first_row().assert_zero(local.clk - local.start_clk);
        builder.when_last_row().assert_zero(local.clk - local.end_clk);
        builder.when_transition().assert_zero(
            next.clk - local.clk - 1 - local.b0 - 2 * local.b1 - 4 * local.b2 - 8 * local.b3
        );
    }
}
