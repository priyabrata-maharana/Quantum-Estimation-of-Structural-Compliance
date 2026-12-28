// Independent CPU replay of the flat OpenQASM 2 subset written by the Q4 experiment runner.
// Compile with g++ -std=c++17 -O3 replay_qasm.cpp -o replay_qasm
// Run ./replay_qasm circuit.qasm [state.txt] to obtain the marginal probabilities.
#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using Complex = std::complex<double>;
using std::string;
static int index_of(const string& s, char reg) {
    auto k = s.find(string(1,reg)+"[");
    if(k==string::npos) throw std::runtime_error("Missing register");
    return std::stoi(s.substr(k+2));
}
int main(int argc, char** argv) {
    try {
        if(argc<2) throw std::runtime_error("Pass the flat measured QASM file.");
        std::ifstream src(argv[1]);
        if(!src) throw std::runtime_error("Cannot open input.");
        std::vector<Complex> state;
        std::vector<int> read;
        string line;
        int gates=0,n=0;
        bool measuring=false;
        while(std::getline(src,line)) {
            std::istringstream ss(line);
            string cmd,args;
            ss>>cmd>>args;
            if(cmd.empty() || cmd=="OPENQASM" || cmd=="include" || cmd=="//") continue;
            if(cmd=="qreg") {
                n=index_of(args,'q');
                if(n<1 || n>24) throw std::runtime_error("Use a 1 to 24 qubit circuit.");
                state.assign(1u<<n,Complex(0)); state[0]=1;
                continue;
            }
            if(cmd=="creg") {
                int m=index_of(args,'c');
                if(m<1 || m>n) throw std::runtime_error("Invalid readout.");
                read.assign(m,-1);
                continue;
            }
            int a=index_of(args,'q');
            if(a<0 || a>=n) throw std::runtime_error("Bad wire.");
            if(cmd=="measure") {
                measuring=true;
                read.at(index_of(line,'c'))=a;
                continue;
            }
            if(measuring) throw std::runtime_error("Expected terminal measurement.");
            auto k=cmd.find('(');
            double angle=k==string::npos?0.0:std::stod(cmd.substr(k+1));
            string op=cmd.substr(0,k);
            int b=a;
            if(op=="cx") {
                b=index_of(args.substr(args.find(',')+1),'q');
                if(b==a || b<0 || b>=n) throw std::runtime_error("Bad CX.");
            }
            if(op!="cx" && op!="h" && op!="x" && op!="ry" && op!="rz")
                throw std::runtime_error("Unknown primitive.");
            ++gates;
            const unsigned bit=1u<<b;
            const double c=std::cos(angle/2),s=std::sin(angle/2),h=1/std::sqrt(2.);
            for(unsigned i=0;i<state.size();++i) {
                if((i&bit) || (op=="cx" && !(i&(1u<<a)))) continue;
                auto &v=state[i], &w=state[i+bit];
                Complex u=v;
                if(op=="h")      {v=(u+w)*h; w=(u-w)*h;}
                else if(op=="x" || op=="cx") std::swap(v,w);
                else if(op=="ry"){v=c*u-s*w; w=s*u+c*w;}
                else             {v*=Complex(c,-s); w*=Complex(c,s);}
            }
        }
        if(read.empty() || std::find(read.begin(),read.end(),-1)!=read.end())
            throw std::runtime_error("Incomplete measurement map.");
        std::vector<double> p(1u<<read.size(),0.);
        std::ofstream dst;
        if(argc>2) { dst.open(argv[2]); if(!dst) throw std::runtime_error("Cannot write state."); }
        for(unsigned i=0; i<state.size(); ++i) {
            unsigned j=0;
            for(unsigned k=0;k<read.size();++k) j|=((i>>read[k])&1u)<<k;
            p[j]+=std::norm(state[i]);
            if(argc>2) dst<<std::setprecision(17)<<state[i].real()<<" "<<state[i].imag()<<"\n";
        }
        std::cout<<"{\"qubits\":"<<n<<",\"gates\":"<<gates<<",\"marginal\":[";
        for(unsigned j=0;j<p.size();++j) std::cout<<(j?",":"")<<std::setprecision(17)<<p[j];
        std::cout<<"]}\n";
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
