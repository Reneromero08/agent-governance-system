/* All byte arithmetic is relative to the complete object. A three-byte
 * instruction may straddle the boundary between key and high. Neither
 * a typed pointer across the two arrays nor an unaligned word is used. */
_Static_assert(__builtin_offsetof(CmStorage,key)==0U,"Key array offset");
_Static_assert(__builtin_offsetof(CmStorage,high)==4U*CM_U,"Contiguous arrays");
_Static_assert(sizeof(((CmStorage *)0)->high)==4U*CM_U,"High array bounds");
_Static_assert(sizeof(unsigned char)==sizeof(uint8_t),"Byte width");

static inline unsigned span_room(unsigned count,unsigned pc,unsigned ordinary) {
    return count<=CM_U && pc<=CM_D && ordinary<=count &&
           3U*pc+2U*ordinary<=4U*(2U*CM_U-count);
}

/* Do not stage raw rows in the low array. If the compressed prefix ends
 * there, the full high array remains available for staging. Otherwise
 * use the first word after the prefix, including its last partial word. */
static inline unsigned span_row(unsigned count,unsigned pc) {
    unsigned free_words=CM_U-count;
    unsigned words=(3U*pc+3U)/4U;
    return words>free_words?words-free_words:0U;
}
static inline unsigned char *span_start(unsigned count) {
    return (unsigned char *)&CM+4U*count;
}
