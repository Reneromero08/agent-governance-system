/* oscgen.c - the guest program for E40.
 *
 * Builds four 10 s, 4-channel, 32-bit, 48 kHz WAVs, one per cell, from the
 * Kuramoto dynamics on the public ring graph. The audio carrier is 1 kHz; the
 * slow Kuramoto phase is the modulation. Channel c carries oscillator c.
 *
 * This is the QEMU guest's only job. It is class (a): the dynamics is computed,
 * not physical. See goals/QEMU_EVO_REPORT.md.
 *
 * gcc -O2 -static -o oscgen oscgen.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#define N 8
#define SR 48000
#define F0 1000.0

static void put32(FILE *f, uint32_t v){ fwrite(&v,4,1,f); }
static void put16(FILE *f, uint16_t v){ fwrite(&v,2,1,f); }

int main(int argc,char**argv){
  const char *mode = argc>1?argv[1]:"fm";
  double delta = argc>2?atof(argv[2]):0.6;
  double secs = argc>3?atof(argv[3]):10.0;
  const char *out = argc>4?argv[4]:"/mnt/osc.wav";
  double J[N][N]; memset(J,0,sizeof(J));
  for(int i=0;i<N;i++){ J[i][(i+1)%N]=1.0; J[(i+1)%N][i]=1.0; }
  if(!strcmp(mode,"defect")){ J[0][N-1]=J[N-1][0]=-1.0; }
  else if(!strcmp(mode,"random")){ J[0][N-1]=J[N-1][0]=-1.0; J[2][3]=J[3][2]=-1.0; J[5][6]=J[6][5]=-1.0; }
  else if(!strcmp(mode,"null")){ memset(J,0,sizeof(J)); }
  double phi[N]; unsigned long long seed=12345;
  for(int i=0;i<N;i++){ seed=seed*6364136223846793005ULL+1; phi[i]=2*M_PI*((seed>>33)&0xffff)/65536.0; }
  long total=(long)(secs*SR);
  FILE *f=fopen(out,"wb");
  uint32_t data=(uint32_t)(total*4*4);
  fwrite("RIFF",1,4,f); put32(f,36+data); fwrite("WAVE",1,4,f);
  fwrite("fmt ",1,4,f); put32(f,16); put16(f,1); put16(f,4); put32(f,SR); put32(f,SR*4*4); put16(f,4*4); put16(f,32);
  fwrite("data",1,4,f); put32(f,data);
  double K=0.5, dt=1.0/SR;
  int32_t buf[4];
  for(long t=0;t<total;t++){
    double dphi[N];
    for(int i=0;i<N;i++){
      double s=0;
      for(int j=0;j<N;j++) if(J[i][j]!=0) s+=J[i][j]*sin(phi[j]-phi[i]);
      dphi[i]=(i%2==0?delta:-delta)+K*s;
    }
    for(int i=0;i<N;i++) phi[i]+=dt*dphi[i];
    for(int c=0;c<4;c++){
      double v=0.3*cos(2*M_PI*F0*t/SR+phi[c]);
      buf[c]=(int32_t)(v*2147483647.0);
    }
    fwrite(buf,4,4,f);
  }
  fclose(f);
  printf("wrote %s mode=%s delta=%.3f secs=%.1f\n",out,mode,delta,secs);
  return 0;
}
