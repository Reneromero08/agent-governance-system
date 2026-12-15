/* Integer upper triangle of W^T W. One column at a time. Each dot is
 * rounded exactly once, after adding all its products in signed int64.
 * The three implementations trade contiguous reads for scratch space. */
typedef struct { uint64_t trace, squares; } V16Moments;

static inline void v16_add_dot(V16Moments *m, int64_t dot, int diagonal) {
    int64_t g = dot >> 12;
    if (diagonal) m->trace += (uint64_t)g;
    m->squares += (diagonal ? 1ULL : 2ULL) * (uint64_t)(g*g);
}

static V16Moments v16_gram(const int16_t w[P57_D][P57_D]) {
    V16Moments m = {0, 0};
    for (unsigned i=0; i<P57_D; ++i) {
#if V16_GRAM == 1
        int64_t dots[P57_D] = {0};
        for (unsigned k=0; k<P57_D; ++k) {
            int32_t a=w[k][i];
            if (!a) continue;
            for (unsigned j=i; j<P57_D; ++j)
                dots[j] += (int64_t)a*w[k][j];
        }
        for (unsigned j=i; j<P57_D; ++j) v16_add_dot(&m, dots[j], i==j);
#elif V16_GRAM == 2 || V16_GRAM == 3
        _Static_assert(P57_D <= 256, "Use a wider index at larger dimensions");
        uint8_t rows[P57_D];
        unsigned count=0;
        for (unsigned k=0; k<P57_D; ++k)
            if (w[k][i]) rows[count++]=(uint8_t)k;
        if (!count) continue;
#if V16_GRAM == 3
        if (count*4U > P57_D) {
            for (unsigned j=i; j<P57_D; ++j) {
                int64_t dot=0;
                for (unsigned k=0; k<P57_D; ++k) dot += (int64_t)w[k][i]*w[k][j];
                v16_add_dot(&m, dot, i==j);
            }
            continue;
        }
        if (count==1) {
            unsigned k=rows[0];
            for (unsigned j=i; j<P57_D; ++j)
                v16_add_dot(&m, (int64_t)w[k][i]*w[k][j], i==j);
            continue;
        }
#endif
        for (unsigned j=i; j<P57_D; ++j) {
            int64_t dot=0;
            for (unsigned l=0; l<count; ++l) {
                unsigned k=rows[l];
                dot += (int64_t)w[k][i]*w[k][j];
            }
            v16_add_dot(&m, dot, i==j);
        }
#else
#error Unknown V16 Gram method
#endif
    }
    return m;
}
