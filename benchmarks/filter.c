/* Complete-data reference for the six-state US history. Reuse only C fixture
 * loading, LU, matrix-vector products and constraint tests from the simulator. */
#define FILTER_ONLY
#include "reference.c"


typedef struct {
    int rows, cols;
    double v[36];
} Mat;

typedef struct {
    Mat p, q, pred, cov, w, gain, innovation;
    Mat state, shock, smooth_cov;
} Step;

static Mat matrix(int n, int k, const double *v) {
    Mat out = {n,k,{0}};
    if (v) memcpy(out.v,v,n*k*sizeof(double));
    return out;
}

static Mat diagonal(int n,double x,double y,double z) {
    Mat a=matrix(n,n,NULL);
    a.v[0]=x; a.v[n+1]=y; a.v[2*n+2]=z;
    return a;
}

static Mat transpose(Mat a) {
    Mat b=matrix(a.cols,a.rows,NULL);
    for(int j=0;j<a.cols;j++)
        for(int i=0;i<a.rows;i++) b.v[j+i*a.cols]=a.v[i+j*a.rows];
    return b;
}

static Mat product(Mat a,Mat b) {
    Mat out=matrix(a.rows,b.cols,NULL);
    for(int j=0;j<b.cols;j++)
        dgemv_add(out.v+j*a.rows,a.v,b.v+j*b.rows,a.rows,a.cols);
    return out;
}

static Mat sum(Mat a,Mat b,double scale) {
    for(int i=0;i<a.rows*a.cols;i++) a.v[i]+=scale*b.v[i];
    return a;
}

static Mat sandwich(Mat a, Mat v) {
    return product(product(a,v),transpose(a));
}

static double logdet(Mat lu) {
    double d=0;
    for(int i=0;i<lu.rows;i++) d+=log(fabs(lu.v[i*(lu.rows+1)]));
    return d;
}

static Mat symmetric(Mat a) {
    a=sum(a,transpose(a),1);
    for(int i=0;i<a.rows*a.cols;i++) a.v[i]*=0.5;
    return a;
}

static double filter(const ModelFixture *f, const double *ys, Step *cache, int pkf) {
    Mat ref=matrix(6,6,f->p_ref), impact=matrix(6,3,f->q_ref);
    Mat s=diagonal(3,1e-4,2.5e-5,2.5e-5), r=diagonal(3,1e-6,1e-6,1e-7);
    Mat h=matrix(3,6,NULL), id=matrix(6,6,NULL);
    for(int j=0;j<6;j++) id.v[7*j]=1;
    for(int j=0;j<3;j++) h.v[4*j]=1;
    Mat x=matrix(6,1,NULL), cov=matrix(6,6,NULL);
    if(pkf){
        cov=sandwich(impact,s);
        Mat power=ref;
        for(int i=0;i<100;i++){
            Mat inc=sandwich(power,cov);
            cov=sum(cov,inc,1);
            double norm=0;
            for(int j=0;j<36;j++) norm=fmax(norm,fabs(inc.v[j]));
            if(norm<1e-15) break;
            power=product(power,power);
        }
    }
    int H=f->max_horizon;
    uint8_t g[MAX_H]={0}, next[MAX_H];
    Mat ps[MAX_H], ds[MAX_H];
    double ll=0, normal=3*log(2*acos(-1));
    for(int t=0;t<f->t_sim;t++){
        memmove(g,g+1,H-1);
        g[H-1]=0;
        for(int iter=0;;iter++){
            if(iter==40 || g[H-1]) exit(9);
            int last=H;
            while(last && !g[last-1]) last--;
            Mat p=ref,d=matrix(6,1,NULL),q=impact;
            int piv[6];
            for(int j=last-1;j>=0;j--){
                const Regime *reg=&f->regimes[g[j]];
                Mat a=matrix(6,6,reg->a);
                Mat m=sum(matrix(6,6,reg->b),product(a,p),1);
                if(lu_factor(m.v,piv,6)) exit(10);
                p=matrix(6,6,reg->neg_c);
                lu_solve_mat(m.v,piv,6,6,p.v);
                d=sum(matrix(6,1,reg->d),product(a,d),1);
                for(int i=0;i<6;i++) d.v[i]*=-1;
                lu_solve_vec(m.v,piv,6,d.v);
                ps[j]=p; ds[j]=d;
                if(!j){
                    q=matrix(6,3,reg->e);
                    for(int i=0;i<18;i++) q.v[i]*=-1;
                    lu_solve_mat(m.v,piv,6,3,q.v);
                }
            }
            Mat pred=sum(product(p,x),d,1);
            Mat v=sum(matrix(3,1,ys+3*t),product(h,pred),-1);
            Mat prev=x,e,post,updated;
            double value;
            if(pkf){
                Mat b=sum(sandwich(p,cov),sandwich(q,s),1);
                Mat fmat=sum(sandwich(h,b),r,1);
                if(lu_factor(fmat.v,piv,3)) exit(11);
                Mat w=diagonal(3,1,1,1);
                lu_solve_mat(fmat.v,piv,3,3,w.v);
                Mat score=product(transpose(h),product(w,v));
                Mat gain=product(product(b,transpose(h)),w);
                Mat l=sum(id,product(gain,h),-1);
                post=sum(pred,product(gain,v),1);
                updated=symmetric(sum(sandwich(l,b),sandwich(gain,r),1));
                prev=sum(x,product(cov,product(transpose(p),score)),1);
                e=product(s,product(transpose(q),score));
                value=-0.5*(normal+logdet(fmat)+product(transpose(v),product(w,v)).v[0]);
                cache[t]=(Step){.p=p,.q=q,.pred=pred,.cov=b,.w=w,.gain=gain,.innovation=v};
            }else{
                Mat jac=product(h,q);
                if(lu_factor(jac.v,piv,3)){
                    memset(g,0,H);
                    continue;
                }
                e=v;
                lu_solve_vec(jac.v,piv,3,e.v);
                double quad=0;
                for(int i=0;i<3;i++) quad+=e.v[i]*e.v[i]/s.v[4*i];
                value=-0.5*(normal+logdet(s)+quad)-logdet(jac);
            }
            Mat cur=prev, shock=product(q,e), first;
            for(int j=0;j<H;j++){
                cur=j<last?sum(product(ps[j],cur),ds[j],1):product(ref,cur);
                if(!j) first=cur=sum(cur,shock,1);
                next[j]=eval_regime(f,g[j],cur.v);
            }
            if(!memcmp(g,next,H)){
                x=pkf?post:first;
                if(pkf) cov=updated;
                ll+=value;
                break;
            }
            memcpy(g,next,H);
        }
    }
    if(pkf){
        Mat lambda=matrix(6,1,NULL), info=matrix(6,6,NULL);
        for(int t=f->t_sim-1;t>=0;t--){
            Step *z=&cache[t];
            Mat lt=transpose(sum(id,product(z->gain,h),-1));
            Mat adj=sum(product(transpose(h),product(z->w,z->innovation)),product(lt,lambda),1);
            Mat n=sum(sandwich(transpose(h),z->w),sandwich(lt,info),1);
            z->state=sum(z->pred,product(z->cov,adj),1);
            z->shock=product(s,product(transpose(z->q),adj));
            z->smooth_cov=sum(z->cov,product(product(z->cov,n),z->cov),-1);
            lambda=product(transpose(z->p),adj);
            info=sandwich(transpose(z->p),n);
        }
    }
    return ll;
}

int main(int argc,char **argv){
    if(argc!=5) return 1;
    ModelFixture f;
    load_fixture(argv[1],&f);
    if(f.n_vars!=6 || f.n_shocks!=3 || f.t_sim!=171) return 2;
    FILE *fp=fopen(argv[2],"rb");
    double ys[513];
    if(!fp || fread(ys,sizeof(double),513,fp)!=513) return 3;
    fclose(fp);
    Step *cache=calloc(171,sizeof(Step));
    int pkf=atoi(argv[3]);
    double ll=0;
    double warm=now_ms();
    do {ll=filter(&f,ys,cache,pkf);} while(now_ms()-warm<50);
    for(int i=-1;i<7;i++){
        double start=now_ms();
        ll=filter(&f,ys,cache,pkf);
        double elapsed=now_ms()-start;
        if(i>=0) printf("%.10g ",elapsed);
    }
    fp=fopen(argv[4],"wb");
    if(!fp) return 4;
    fwrite(&ll,sizeof(double),1,fp);
    if(pkf){
        for(int t=0;t<171;t++) fwrite(cache[t].state.v,sizeof(double),6,fp);
        for(int t=0;t<171;t++) fwrite(cache[t].shock.v,sizeof(double),3,fp);
    }
    free(cache);
    free(f.shocks);
    return fclose(fp);
}
