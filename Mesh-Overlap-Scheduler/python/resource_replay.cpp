// Exact event-driven max-min fluid solver. No model approximation.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>
extern "C" double resource_replay(std::size_t n, std::size_t r,
 const double* amounts, const double* caps, const int* offsets, const int* indices) {
 try {
  std::vector<double> remaining(amounts,amounts+n), rates(n), residual(r), counts(r);
  std::vector<bool> active(n), unfrozen(n), saturated(r);
  double elapsed=0;
  while (true) {
   std::size_t pending=0;
   for(std::size_t i=0;i<n;++i) { active[i]=remaining[i]>1e-7;pending+=active[i]; }
   if(!pending) return elapsed;
   std::copy(caps,caps+r,residual.begin());
   std::fill(rates.begin(),rates.end(),0.0);unfrozen=active;
   while(pending) {
    std::fill(counts.begin(),counts.end(),0.0);
    for(std::size_t i=0;i<n;++i) if(unfrozen[i])
     for(int j=offsets[i];j<offsets[i+1];++j) counts[indices[j]]+=1;
    double step=std::numeric_limits<double>::infinity();
    for(std::size_t j=0;j<r;++j) if(counts[j]) step=std::min(step,residual[j]/counts[j]);
    if(!std::isfinite(step)) return -1;
    step=std::max(0.0,step);
    for(std::size_t j=0;j<r;++j) {
     saturated[j]=counts[j] && residual[j]/counts[j]<=step+std::max(1e-9,step*1e-10);
     residual[j]=std::max(0.0,residual[j]-step*counts[j]);
    }
    std::size_t frozen=0;
    for(std::size_t i=0;i<n;++i) if(unfrozen[i]) {
     rates[i]+=step;
     for(int j=offsets[i];j<offsets[i+1];++j) if(saturated[indices[j]]) {
      unfrozen[i]=false;++frozen;break;
     }
    }
    if(!frozen) return -2;
    pending-=frozen;
   }
   double step=std::numeric_limits<double>::infinity();
   for(std::size_t i=0;i<n;++i) if(active[i] && rates[i]>0) step=std::min(step,remaining[i]/rates[i]);
   if(!std::isfinite(step)) return -3;
   elapsed+=step;
   for(std::size_t i=0;i<n;++i) if(active[i]) remaining[i]=std::max(0.0,remaining[i]-step*rates[i]);
  }
 } catch (...) { return -4; }
}
