/* Reversible 32-bit linear maps. All arithmetic is in Z/(2^32).
 * Even instructions add k*y to x, odd instructions add k*x to y.
 * Two private words hold the before-image for exact checking and rollback.
 * The normal inverse path writes neither of those saved values to the tape. */
#ifndef V16_REVERSIBLE_H
#define V16_REVERSIBLE_H
#include <stdint.h>
typedef struct { uint32_t a,b,c,d; } R60Map;
typedef struct { uint32_t x,y; } R60Pair;
typedef struct { uint32_t i,j,program; } R60Route;

static uint32_t r60_next(uint32_t s) {
    s ^= s<<13;
    s ^= s>>17;
    return s^(s<<5);
}

static R60Route r60_route(uint32_t s) {
    uint32_t i=s%4000U;
    R60Route r={i,(i+1U+((s>>16)%3999U))%4000U,s>>28};
    return r;
}

static uint32_t r60_load(const uint8_t *p) {
    return p[0] | (uint32_t)p[1]<<8 | (uint32_t)p[2]<<16 | (uint32_t)p[3]<<24;
}

/* Compile by forward row updates. Validate by multiplying on the right
 * in reverse order. Checking all four entries proves equality on all
 * inputs since both maps are linear over the same ring. */
static int r60_compile(const uint8_t *program, uint32_t n, R60Map *out) {
    if (!n || n>128U) return 0;
    R60Map m={1,0,0,1}, v={1,0,0,1};
    for (uint32_t i=0; i<n; ++i) {
        uint32_t k=r60_load(program+4*i);
        if (i&1U) { m.c+=k*m.a; m.d+=k*m.b; }
        else      { m.a+=k*m.c; m.b+=k*m.d; }
    }
    for (uint32_t i=n; i>0; ) {
        --i;
        uint32_t k=r60_load(program+4*i);
        if (i&1U) { v.a+=k*v.b; v.c+=k*v.d; }
        else      { v.b+=k*v.a; v.d+=k*v.c; }
    }
    if (m.a!=v.a || m.b!=v.b || m.c!=v.c || m.d!=v.d || m.a*m.d-m.b*m.c!=1U) return 0;
    *out=m;
    return 1;
}

static void r60_linear(volatile uint32_t *u, volatile uint32_t *v, R60Map m) {
    uint32_t x=*u, y=*v;
    *u=m.a*x+m.b*y;
    *v=m.c*x+m.d*y;
}

static int r60_stage(volatile uint32_t *u, volatile uint32_t *v, R60Map m, R60Pair *value) {
    if (u==v || m.a*m.d-m.b*m.c!=1U) return 0;
    const uint32_t before_u=*u, before_v=*v;
    R60Map inverse={m.d,0U-m.b,0U-m.c,m.a};
    const uint32_t x=value->x, y=value->y;
    /* M (M^-1 d + input) = d + M input, for every occupied d. */
    r60_linear(u,v,inverse);
    *u=*u+x;
    *v=*v+y;
    r60_linear(u,v,m);
    uint32_t out_x=*u-before_u, out_y=*v-before_v;
    /* Execute the inverse, independently of the observed output. */
    r60_linear(u,v,inverse);
    *u=*u-x;
    *v=*v-y;
    r60_linear(u,v,m);
    if (*u!=before_u || *v!=before_v || out_x!=m.a*x+m.b*y || out_y!=m.c*x+m.d*y) {
        *u=before_u;
        *v=before_v;
        return 0;
    }
    value->x=out_x;
    value->y=out_y;
    return 1;
}
#endif
