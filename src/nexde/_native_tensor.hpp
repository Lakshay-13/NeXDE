// Straight-line array execution for traced primal, JVP and reverse graphs.
// Shapes and liveness are checked once. Only call-local buffers contain data.
namespace native {
namespace tensor {
enum Kernel { Plus, Minus, Times, Divide, Negative, Square, Cube, Fourth, Sine, Cosine,
              Exponential, Logarithm, Hyperbolic, Root, Reshape, Expand, Reduce, MM, MT, TM, TT, Transpose };

struct Shape {
    int m,n;
    int size() const { return m*n; }
    bool expands(Shape target) const { return (m==1 || m==target.m) && (n==1 || n==target.n); }
};
struct Node {
    Shape shape;
    int op,a,b,last,offset;
};
struct Plan {
    int inputs, capacity=0;
    std::vector<Node> graph;
    void build(PyObject* code,PyObject* outputs,int sources) {
        const int n=count(code,2,4096);
        require(sources>=1 && sources<n);
        inputs=sources;
        for (int i=0;i<n;++i) {
            Node v{};
            auto& s=v.shape;
            require(PyArg_ParseTuple(PyTuple_GET_ITEM(code,i),"iiiii",&s.m,&s.n,&v.op,&v.a,&v.b));
            require(s.m>0 && s.n>0 && s.m<=16777216/s.n);
            v.last=i;
            if (i<inputs) {
                require(v.op==-1);
            } else {
                require(v.op>=Plus && v.op<=Transpose && v.a>=0 && v.a<i && v.b>=0 && v.b<i);
                const auto x=graph[v.a].shape, y=graph[v.b].shape;
                graph[v.a].last=graph[v.b].last=i;
                if (v.op==Transpose) require(x.m==s.n && x.n==s.m);
                else if (v.op>=MM) {
                    bool ta=v.op==TM || v.op==TT, tb=v.op==MT || v.op==TT;
                    require(s.m==(ta ? x.n : x.m) && s.n==(tb ? y.m : y.n)
                            && (ta ? x.m : x.n)==(tb ? y.n : y.m));
                } else if (v.op<=Divide) {
                    require(x.expands(s) && y.expands(s));
                } else if (v.op==Expand) require(x.expands(s));
                else if (v.op==Reduce) require(s.expands(x));
                else require(x.size()==s.size());
            }
            graph.push_back(v);
        }
        const int results=count(outputs,1,4096);
        for (int i=0;i<results;++i)
            graph[integer(PyTuple_GET_ITEM(outputs,i),0,n-1)].last=n;

        // A slot becomes available only after its last use. Source buffers
        // and returned views are never recycled or modified.
        std::vector<std::pair<int,int>> free;
        for (int i=inputs;i<n;++i) {
            Node& node=graph[i];
            const int size=node.shape.size();
            auto fit=std::find_if(free.begin(),free.end(),[&](auto slot){return slot.first==size;});
            if (fit!=free.end()) {
                node.offset=fit->second;
                free.erase(fit);
            } else {
                node.offset=capacity;
                require(capacity<=16777216-size);
                capacity+=size;
            }
            for (int j : {node.a,node.b}) {
                auto& x=graph[j];
                if (j>=inputs && x.last==i) {
                    free.emplace_back(x.shape.size(),x.offset);
                    x.last=-1; // repeated argument
                }
            }
        }
    }
};
constexpr char plan_name[]="nexde.tensor_plan";

PyObject* compile_python(PyObject*,PyObject* args) {
    int inputs;
    PyObject *code,*outputs;
    if (!PyArg_ParseTuple(args,"OOi",&code,&outputs,&inputs)) return nullptr;
    try {
        auto plan=std::make_unique<Plan>();
        plan->build(code,outputs,inputs);
        PyObject* offsets=PyTuple_New(Py_ssize_t(plan->graph.size()));
        if (!offsets) return nullptr;
        for (std::size_t i=0;i<plan->graph.size();++i) {
            auto* offset=PyLong_FromLong(plan->graph[i].offset);
            if (!offset) {Py_DECREF(offsets);return nullptr;}
            PyTuple_SET_ITEM(offsets,i,offset);
        }
        auto* cap=PyCapsule_New(plan.get(),plan_name,[](PyObject* obj){
            delete static_cast<Plan*>(PyCapsule_GetPointer(obj,plan_name));
        });
        if (!cap) {Py_DECREF(offsets);return nullptr;}
        const int size=plan->capacity;
        plan.release();
        return Py_BuildValue("NiN",cap,size,offsets);
    } catch (Invalid&) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError,"invalid tensor program");
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    return nullptr;
}

template<class T,class Op>
inline void binary(T* __restrict z, Shape s, const T* x,Shape a,const T* y,Shape b,Op op) {
    if (s.size()==a.size() && s.size()==b.size()) {
        for (int i=0;i<s.size();++i) z[i]=op(x[i],y[i]);
        return;
    }
    for (int i=0;i<s.m;++i) {
        for (int j=0;j<s.n;++j)
            z[i*s.n+j]=op(x[(a.m==1 ? 0 : i*a.n)+(a.n==1 ? 0 : j)],
                          y[(b.m==1 ? 0 : i*b.n)+(b.n==1 ? 0 : j)]);
    }
}

template<class T>
void unary(int op, T* __restrict z,const T* x,int n) {
#if defined(__APPLE__) && defined(__aarch64__)
    if constexpr (std::is_same_v<T,double>) {
        if (op==Sine) return vvsin(z,x,&n);
        if (op==Cosine) return vvcos(z,x,&n);
        if (op==Exponential) return vvexp(z,x,&n);
        if (op==Logarithm) return vvlog(z,x,&n);
    } else {
        if (op==Sine) return vvsinf(z,x,&n);
        if (op==Cosine) return vvcosf(z,x,&n);
        if (op==Exponential) return vvexpf(z,x,&n);
        if (op==Logarithm) return vvlogf(z,x,&n);
    }
#endif
    switch (op) {
    case Negative: for (int i=0;i<n;++i) z[i]=-x[i]; break;
    case Square: for (int i=0;i<n;++i) z[i]=x[i]*x[i]; break;
    case Cube: for (int i=0;i<n;++i) z[i]=x[i]*x[i]*x[i]; break;
    case Fourth: for (int i=0;i<n;++i) { T v=x[i]*x[i]; z[i]=v*v; } break;
    case Sine: for (int i=0;i<n;++i) z[i]=std::sin(x[i]); break;
    case Cosine: for (int i=0;i<n;++i) z[i]=std::cos(x[i]); break;
    case Exponential: for (int i=0;i<n;++i) z[i]=std::exp(x[i]); break;
    case Logarithm: for (int i=0;i<n;++i) z[i]=std::log(x[i]); break;
    case Hyperbolic: activate(z,x,n); break;
    case Root: for (int i=0;i<n;++i) z[i]=std::sqrt(x[i]); break;
    case Reshape: std::copy_n(x,n,z); break;
    }
}

template<class T>
void run(const Plan& plan,Buffer& memory,PyObject* sources) {
    count(sources,plan.inputs,plan.inputs);
    const char dtype=sizeof(T)==8 ? 'd' : 'f';
    require(memory.has_type(dtype,sizeof(T),alignof(T)) && memory.view.len==plan.capacity*Py_ssize_t(sizeof(T)));
    std::vector<const T*> data(plan.graph.size());
    std::vector<Buffer> arrays(plan.inputs);
    for (int i=0;i<plan.inputs;++i) {
        auto& b=arrays[i];
        require(b.get(PyTuple_GET_ITEM(sources,i)) && b.has_type(dtype,sizeof(T),alignof(T))
                && b.view.len==plan.graph[i].shape.size()*Py_ssize_t(sizeof(T)) && !memory.overlaps(b));
        data[i]=b.data<T>();
    }
    Py_BEGIN_ALLOW_THREADS
    for (int i=plan.inputs;i<int(plan.graph.size());++i) {
        const Node& node=plan.graph[i];
        const Shape s=node.shape,a=plan.graph[node.a].shape,b=plan.graph[node.b].shape;
        const T *x=data[node.a], *y=data[node.b];
        T* z=memory.data<T>()+node.offset;
        data[i]=z;
        switch (node.op) {
        case Plus: binary(z,s,x,a,y,b,[](T l,T r){return l+r;}); break;
        case Minus: binary(z,s,x,a,y,b,[](T l,T r){return l-r;}); break;
        case Times: binary(z,s,x,a,y,b,[](T l,T r){return l*r;}); break;
        case Divide: binary(z,s,x,a,y,b,[](T l,T r){return l/r;}); break;
        case Expand: binary(z,s,x,a,x,a,[](T l,T){return l;}); break;
        case MM: product<false,false>(s.m,s.n,a.n,x,y,z); break;
        case MT: product<false,true>(s.m,s.n,a.n,x,y,z); break;
        case TM: product<true,false>(s.m,s.n,a.m,x,y,z); break;
        case TT: product<true,true>(s.m,s.n,a.m,x,y,z); break;
        case Transpose:
            for (int j=0;j<a.m;++j)
                for (int k=0;k<a.n;++k) z[k*a.m+j]=x[j*a.n+k];
            break;
        case Reduce:
            if (s.n==a.n && s.m<a.m) {
                std::fill_n(z,s.n,T(0));
                for (int j=0;j<a.m;++j)
                    for (int k=0;k<a.n;++k) z[k]+=x[j*a.n+k];
            } else {
                const int width=a.size()/s.size();
                for (int j=0;j<s.size();++j) z[j]=dot<T>(x+j*width,nullptr,width);
            }
            break;
        default: unary(node.op,z,x,s.size());
        }
    }
    Py_END_ALLOW_THREADS
}

PyObject* run_python(PyObject*,PyObject* args) {
    PyObject *cap,*sources,*output;
    if (!PyArg_ParseTuple(args,"OOO",&cap,&sources,&output)) return nullptr;
    auto* plan=static_cast<const Plan*>(PyCapsule_GetPointer(cap,plan_name));
    if (!plan) return nullptr;
    Buffer dst;
    if (!dst.get(output,true)) return nullptr;
    try {
        if (dst.view.itemsize==8) run<double>(*plan,dst,sources);
        else run<float>(*plan,dst,sources);
        Py_RETURN_NONE;
    } catch (Invalid&) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError,"incompatible tensor execution buffers");
    } catch (const std::bad_alloc&) {return PyErr_NoMemory();}
    return nullptr;
}

} // namespace tensor
} // namespace native
