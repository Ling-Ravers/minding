///in this sample
///use 'a' for singal Tesnore
///use 't1''t2' for more than one Tensors
///output for final Tensor
///s1 s2 for coloum an row,s11 s22 to distinct from from each Tensors
use std::rc::Rc;

pub type ID = usize;

pub struct Tensor{
    pub data : Rc<Vec<f32>>, //matrix data : Wq/Wk 
    pub schema : Rc<Vec<usize>>, // Head/Size/Batch : shared Rc , clone is O(1) (no re-alloc)
    pub grad : Option<Vec<f32>>, //no need grad if forward
    pub operation : Operation, // used operation
    pub is_gard : bool //true
}

pub struct Graph{//to complish a graph
    pub nodes : Vec<Tensor>,
}

#[derive(Clone)]
// ==================== Operator overview (Operation enum) ====================
// The graph stores one Tensor node per operator. `Operation` records which
// operator produced a node and from which predecessor IDs; `backward()` walks
// node IDs in reverse order and dispatches gradients by matching `Operation`.
//   Base          : trainable parameter leaf, no predecessors
//   Embedding     : lookup, Y[n,:] = table[ids[n],:]                    -> [N, D]
//   RMSNormMul    : fused RMSNorm + gamma, y = (x/r)*gamma              -> [N, D]
//   Matmulti      : batched matmul with batch broadcast, C = A @ B      -> [.., m, n]
//   Reshape       : schema-only view sharing the Rc buffer, flat order unchanged
//   Permute       : axis reorder, out dim i = in dim order[i]
//   RoPe          : rotary position encoding, rotate (x_2i, x_2i+1) by pos*theta_i
//   Transpose     : swap last two dims [..,r1,r2] -> [..,r2,r1]
//   Mask          : causal mask, -1e9 where j > i
//   SoftMax       : last-dim softmax with fused 1/sqrt(division) scale
//   Add           : broadcast addition
//   SwiGLU        : fused swish(gate) * up
//   CrossEntropy  : mean negative log-likelihood, scalar loss [1]
pub enum Operation{
    Base, // start node : trainable param
    Embedding(ID,Vec<usize>),
    RMSNormMul(ID,ID), // fused rms_norm(x) * gamma ; one node instead of norm + mul
    Matmulti(ID,ID),
    Reshape(ID),
    Permute(ID,Vec<usize>),
    RoPe(ID,usize),
    Transpose(ID),
    Mask(ID), // causal mask on input [..,T,T] : out=in on/below diag , -1e9 above
    SoftMax(ID,f32), // softmax(x / sqrt(division)) over last dim ; scale fused in
    Add(ID,ID),
    SwiGLU(ID,ID), // fused swish(gate) * up ; backward computes both grads directly
    CrossEntropy(ID,Vec<usize>),
}

/// splitmix64-based uniform [-0.1 , 0.1) values for flat indices
/// `offset .. offset+len`. `Graph::init` uses offset 0 ; train.rs uses it when
/// growing the tied embedding table (dynamic tokenizer) so a row appended later
/// has exactly the values it would have had if the vocab had been that large at
/// build time (seed stays the same , the hash input is the flat index).
// Operator: init_values (deterministic uniform init via splitmix64)
// Purpose:  Generate pseudorandom uniform values for flat indices
//           offset..offset+len, used to build Base parameter tensors.
//           Hashing the GLOBAL flat index (not call order) means rows appended
//           when growing the vocab have exactly the values a one-shot build
//           with the same seed and flat indices would produce.
// Math:     z = splitmix64(i ^ (seed * 0xBF58476D1CE4E5B9));
//           u = (z >> 40) / 2^24 in [0, 1);
//           w_i = (u - 0.5) * 0.2 ~ U[-0.1, 0.1).
pub fn init_values(offset: usize, len: usize, seed: u32) -> Vec<f32> {
    (0..len).map(|j| -> f32 {
        let i = offset + j;
        let mut z = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (seed as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u64 << 24) as f32); // [0,1)
        (u - 0.5) * 0.2
    }).collect()
}

impl Graph{
    pub fn new()->Self{
        Graph {nodes : Vec::new()}
    }
    //retuen an ID
    //schema : impl Into<Rc<Vec<usize>>> accepts BOTH a fresh Vec<usize> (new shape)
    //and an existing Rc<Vec<usize>> (shared shape) ; both are stored as Rc.
    fn push(&mut self, data : Vec<f32>,schema:impl Into<Rc<Vec<usize>>>,operation : Operation,i_g:bool)->ID{
        self.push_rc(Rc::new(data),schema.into(),operation,i_g)
    }
    //push an ALREADY-shared Rc : reshape uses this to share the buffer without cloning
    fn push_rc(&mut self, data : Rc<Vec<f32>>,schema:Rc<Vec<usize>>,operation : Operation,i_g:bool)->ID{
        let id = self.nodes.len();
        self.nodes.push(Tensor { data, grad: None, schema, operation, is_gard:i_g });
        id
    }
    //initallize the base matrix : uniform in [-0.1 , 0.1] from splitmix64(flat_index , seed)
    //WHY a hash and not sin(i*a + seed*b) : that formula is SEPARABLE in (row , col)
    //because flat i = r*C + c -> phase = (a*C)*r + a*c + const , so every row is a
    //phase-shifted copy of the same 1D pattern. splitmix64 breaks that structure :
    //every element is independent (measured effective rank ~5/256 with sin init).
    // Operator: init (Base parameter node construction)
    // Purpose:  Create a trainable leaf node (Operation::Base) initialized
    //           uniformly in [-0.1, 0.1) via splitmix64. All Base nodes must be
    //           built before any activation: prune_after_step keeps only Base,
    //           so parameter IDs stay stable for the whole training run.
    // Math:     w in R^{prod(schema)},
    //           w_flat[i] = init_values(0, prod(schema), seed)[i] ~ iid U[-0.1, 0.1).
    pub fn init(&mut self,schema:Vec<usize>,seed : u32) ->ID{
        let len = schema.iter().product();
        let data = init_values(0, len, seed);
        self.push(data, schema, Operation::Base, true)
    }

    // ==================== forward ops : SAME ORDER as Operation enum ====================
    // ---- Embedding ----
    ///table:[V,D] , ids:[N] , output:[N,D] , out[n] = table[ids[n]]
    // Operator: Embedding (token lookup table)
    // Purpose:  Map a sequence of token ids to vectors; backward is scatter-add,
    //           summing gradients of repeated ids back into their table rows.
    // Math:     table in R^{V x D}, ids in {0..V-1}^N:
    //           Y[n,:] = table[ids[n],:], Y in R^{N x D};
    //           dL/dtable[t,:] = sum_{n: ids[n]=t} dL/dY[n,:].
    pub fn embedding(&mut self,table : ID,ids:Vec<usize>)->ID{
        let t = &self.nodes[table].data;
        let (_,d) = (self.nodes[table].schema[0],self.nodes[table].schema[1]);
        let mut output : Vec<f32> = vec![0.0;ids.len()*d];
        for (n,&tid) in ids.iter().enumerate(){
            output[n*d..(n+1)*d].copy_from_slice(&t[tid*d..(tid+1)*d]);
        }
        let i_g = self.nodes[table].is_gard;
        self.push(output,vec![ids.len(),d],Operation::Embedding(table,ids),i_g)
    }
    // ---- RMSNormMul ----
    /// fused rms_norm(x) * gamma : x [N,D] , gamma [D] -> [N,D] .
    /// same math as rms_norm then mul(z,gamma) but one node instead of two :
    /// saves one [N,D] activation buffer in fwd+bwd.
    // Operator: RMSNormMul (fused RMS normalization + per-dim scale)
    // Purpose:  Merge rms_norm and elementwise gamma into one graph node,
    //           saving one [N,D] activation buffer in fwd+bwd.
    // Math:     For each row x in R^D, eps = 1e-4:
    //           r = sqrt((1/D) * sum_j x_j^2 + eps),
    //           y_j = (x_j / r) * gamma_j.
    //           Backward: dot = sum_k (dy_k * gamma_k) * x_k,
    //                     dx_j = dy_j * gamma_j / r - x_j * dot / (r^3 * D),
    //                     dgamma_j = sum_i dy_{i,j} * x_{i,j} / r_i.
    pub fn rms_norm_mul(&mut self, idx: ID, gamma: ID) -> ID {
        let epsilon: f32 = 1e-4;
        let a = &self.nodes[idx].data;
        let g = &self.nodes[gamma].data;
        let (s1, s2) = (self.nodes[idx].schema[0], self.nodes[idx].schema[1]);
        assert_eq!(g.len(), s2, "rms_norm_mul: gamma len must equal last dim");
        let mut output = vec![0.0f32; s1 * s2];
        for i in 0..s1 {
            let x_row = &a[i * s2..(i + 1) * s2];
            let sum_sq: f32 = x_row.iter().map(|x| x * x).sum();
            let inv_r = 1.0 / ((sum_sq / s2 as f32) + epsilon).sqrt();
            for ((o, &x), &gv) in output[i * s2..(i + 1) * s2].iter_mut().zip(x_row).zip(g.iter()) {
                *o = x * inv_r * gv;
            }
        }
        let i_g = self.nodes[idx].is_gard || self.nodes[gamma].is_gard;
        self.push(output, vec![s1, s2], Operation::RMSNormMul(idx, gamma), i_g)
    }
    // ---- Matmulti ----
    //raw batched matmul : a:[..ba,m,k] @ b:[..bb,k,n] -> [..bc,m,n]
    //pure data transformation , NO push / NO node. SHARED by forward mat_mul AND
    //backward (dC@B^T and A^T@dC are just matmuls) -- only ONE copy of the triple loop.
    //returns (output data , output schema) so the caller knows the result shape.
    // Operator: mat_mul_raw (batched broadcast matmul, pure data kernel)
    // Purpose:  Shared triple loop for forward matmul and backward dC@B^T /
    //           A^T@dC; does not push a graph node.
    // Math:     A:[..ba,m,k], B:[..bb,k,n], batch dims right-aligned and
    //           broadcast to bc = broadcast(ba, bb):
    //           C[r,i,j] = sum_{p=0..k-1} A[pA(r),i,p] * B[pB(r),p,j],
    //           C:[..bc,m,n]. Loop order i-j-k; master is a scalar reference
    //           implementation (no SIMD / micro-kernel).
    pub(super) fn mat_mul_raw(&self,a : &[f32],a_sch : &[usize],b : &[f32],b_sch : &[usize])->(Vec<f32>,Vec<usize>){
        assert!(a_sch.len()>=2 && b_sch.len()>=2,"matmul needs at least 2 dims!!!");
        //last two dims are matrix dims , leading dims are batch dims (broadcast)
        let (m,k) = (a_sch[a_sch.len()-2],a_sch[a_sch.len()-1]);
        let (k2,n) = (b_sch[b_sch.len()-2],b_sch[b_sch.len()-1]);
        assert_eq!(k,k2,"matmul must be match!!!");
        let batch_a : Vec<usize> = a_sch[..a_sch.len()-2].to_vec();
        let batch_b : Vec<usize> = b_sch[..b_sch.len()-2].to_vec();
        let out_batch = self.broadcast_sch(&batch_a,&batch_b);
        let mut out_sch = out_batch.clone();
        out_sch.extend_from_slice(&[m,n]);
        let nb = out_batch.iter().product::<usize>().max(1);//empty batch -> 1
        let mut output : Vec<f32> = vec![0.0f32;nb*m*n];
        //i-j-k per batch
        for r in 0..nb{
            let p1 = self.broadcast_pos(&out_batch,&batch_a,r);//this batch's A slice
            let p2 = self.broadcast_pos(&out_batch,&batch_b,r);//this batch's B slice
            for i in 0..m{
                for j in 0..n{
                    let mut o = 0.0;
                    for p in 0..k{
                        o += a[(p1*m+i)*k+p]*b[(p2*k+p)*n+j];
                    }
                    output[(r*m+i)*n+j] = o;
                }
            }
        }
        (output,out_sch)
    }
    // Operator: Matmulti (matmul graph node)
    // Purpose:  Compute via mat_mul_raw and push an Operation::Matmulti node
    //           for automatic differentiation.
    // Math:     C = A @ B; backward with batch broadcast reduction:
    //           dA = reduce_to(dC @ B^T, shape(A)),
    //           dB = reduce_to(A^T @ dC, shape(B)).
    pub fn mat_mul(&mut self,id1 : ID,id2 : ID)->ID{
        //forward = mat_mul_raw (the single shared computation) + push a node
        let sch1 = self.nodes[id1].schema.clone();
        let sch2 = self.nodes[id2].schema.clone();
        let (output,out_sch) = self.mat_mul_raw(&self.nodes[id1].data,&sch1,&self.nodes[id2].data,&sch2);
        let i_g = self.nodes[id1].is_gard || self.nodes[id2].is_gard;
        self.push(output,out_sch,Operation::Matmulti(id1, id2),i_g)
    }
    // ---- Reshape ----
    //reshape : reinterpret schema WITHOUT copying data (shares the Rc buffer)
    //row-major flat order unchanged , so only the schema changes
    // Operator: Reshape (zero-copy view)
    // Purpose:  Replace only the schema and share the same Rc<Vec<f32>> buffer;
    //           row-major flat order is unchanged and gradients pass through.
    // Math:     flat(Y) = flat(X), prod(new_schema) = prod(old_schema),
    //           Y = X.reshape(new_schema).
    pub fn reshape(&mut self,id:ID,new_schema:Vec<usize>)->ID{
        let len_old = self.nodes[id].schema.iter().product::<usize>();
        let len_new = new_schema.iter().product::<usize>();
        assert_eq!(len_old,len_new,"reshape : element count must match!!!");
        let data = self.nodes[id].data.clone();//Rc clone = O(1) , shares buffer
        let i_g = self.nodes[id].is_gard;
        self.push_rc(data,Rc::new(new_schema),Operation::Reshape(id),i_g)
    }
    // ---- Permute ----
    //permute dims : output dim i = input dim order[i]
    //e.g. head split [B,T,H,d] -> [B,H,T,d] uses order [0,2,1,3]
    // Operator: Permute (axis reorder)
    // Purpose:  Reorder tensor axes by `order`, e.g. [B,T,H,d] -> [B,H,T,d]
    //           with order=[0,2,1,3]; backward permutes again by the inverse.
    // Math:     Y_{i_0,...,i_{n-1}} = X_{c_0,...,c_{n-1}}, where
    //           c_{order[k]} = i_k, i.e. c_j = i_{inv[j]} with inv[order[i]] = i.
    pub fn permute(&mut self,id:ID,order:Vec<usize>)->ID{
        let in_sch = self.nodes[id].schema.clone();
        assert_eq!(in_sch.len(),order.len(),"permute order rank must match schema!!!");
        let out_sch : Vec<usize> = order.iter().map(|&d| in_sch[d]).collect();
        let output = self.permute_raw(&self.nodes[id].data,&in_sch,&out_sch,&order);
        let i_g = self.nodes[id].is_gard;
        self.push(output,out_sch,Operation::Permute(id,order),i_g)
    }
    //raw permute : for each OUTPUT position , decode coords , map to input coords via
    //inverse permutation (input coord j = output coord inv[j]) , read input data
    // Operator: permute_raw (Permute data kernel)
    // Purpose:  Walk output positions in row-major order, convert each to the
    //           input index via the inverse permutation, and copy; reused by
    //           both forward Permute and backward.
    // Math:     in_pos = sum_{j=0..n-1} (prod_{l<j} in_sch[l]) * coords[inv[j]],
    //           where coords = decode_pos(out_sch, r).
    pub(super) fn permute_raw(&self,data:&[f32],in_sch:&[usize],out_sch:&[usize],order:&[usize])->Vec<f32>{
        let n = out_sch.len();
        let out_len = out_sch.iter().product::<usize>();
        let mut output = vec![0.0f32;out_len];
        //inverse permutation : inv[order[i]] = i
        let mut inv = vec![0usize;n];
        for i in 0..n{ inv[order[i]] = i; }
        let mut coords = vec![0usize;n];
        for r in 0..out_len{
            //decode r into OUTPUT coords (row-major)
            self.decode_pos(out_sch,r,&mut coords);
            //input flat pos : input coord j = output coord inv[j]
            let mut in_pos = 0;
            for j in 0..n{
                in_pos = in_pos*in_sch[j] + coords[inv[j]];
            }
            output[r] = data[in_pos];
        }
        output
    }
    // ---- RoPe ----
    ///RoPE : rotate each pair (x[2i],x[2i+1]) by angle = pos * theta_i
    ///theta_i = 10000^(-2i/dim) , pos = sequence position of the row
    ///schema must be [..., T, dim] : pos = (flat/dim) % T
    ///[cos -sin][x0]   [x0*cos - x1*sin]
    ///[sin  cos][x1] = [x0*sin + x1*cos]
    // Operator: RoPe (rotary position encoding)
    // Purpose:  Rotate pairs of the last head_dim coordinates of Q/K by the
    //           sequence position pos, injecting relative position information.
    //           The rotation is orthogonal, so backward is R(pos)^T (just flip
    //           the sign of sin) and needs no saved state.
    // Math:     For pair i in 0..dim/2-1, theta_i = 10000^{-2i/dim},
    //           alpha = pos * theta_i:
    //           y_{2i}   = x_{2i} cos(alpha) - x_{2i+1} sin(alpha)
    //           y_{2i+1} = x_{2i} sin(alpha) + x_{2i+1} cos(alpha)
    //           Backward: dx_{2i}   = dy_{2i} cos(alpha) + dy_{2i+1} sin(alpha)
    //                     dx_{2i+1} = -dy_{2i} sin(alpha) + dy_{2i+1} cos(alpha).
    pub fn rope(&mut self,id:ID,dim : usize)->ID{
        let a = &self.nodes[id].data;
        let sch = self.nodes[id].schema.clone();
        assert!(sch.len()>=2 && sch[sch.len()-1]==dim,"rope : last dim must be head dim!!!");
        let t = sch[sch.len()-2];//sequence length
        let base:f32 = 10000.0;
        let len :usize= sch.iter().product();
        let mut output:Vec<f32> = vec![0.0;len];
        for r in (0..len).step_by(2){//r = pair start (even)
            let pos = (r / dim) % t;           //sequence position of this pair
            let i = (r % dim) / 2;             //frequency index within head
            let theta:f32 = base.powf(-(2.0*i as f32)/(dim as f32));
            let angle = pos as f32 * theta;   //angle = pos * theta ← position!
            let (cos,sin) = (angle.cos(),angle.sin());
            output[r]   = a[r]*cos - a[r+1]*sin;
            output[r+1] = a[r]*sin + a[r+1]*cos;
        }
        let i_g = self.nodes[id].is_gard;
        self.push(output, sch, Operation::RoPe(id,dim), i_g)
    }
    // ---- Transpose ----
    //transpose the LAST TWO dims , batch dims untouched : [..,r1,r2] -> [..,r2,r1]
    // Operator: Transpose (swap last two dims)
    // Purpose:  Swap the last two dimensions, leaving batch dims untouched;
    //           used for K^T and the tied LM head [V,D] -> [D,V]. Self-inverse,
    //           so backward also calls transpose_raw.
    // Math:     X:[..,r1,r2] -> Y:[..,r2,r1], Y[..,j,i] = X[..,i,j].
    pub fn transpose(&mut self,id:ID)->ID{
        let sch = self.nodes[id].schema.clone();
        assert!(sch.len()>=2,"transpose needs at least 2 dims!!!");
        let (r1,r2) = (sch[sch.len()-2],sch[sch.len()-1]);
        let batch : Vec<usize> = sch[..sch.len()-2].to_vec();
        let mut new_sch = batch.clone();
        new_sch.extend_from_slice(&[r2,r1]);
        let output = self.transpose_raw(&self.nodes[id].data,&batch,r1,r2);
        let i_g = self.nodes[id].is_gard;
        self.push(output,new_sch,Operation::Transpose(id),i_g)
    }
    //batched transpose : data:[..batch,r1,r2] -> [..batch,r2,r1]
    // Operator: transpose_raw (last-two-dim transpose kernel)
    // Purpose:  Transpose each batch slice; shared by forward Transpose and
    //           backward Matmulti (constructing A^T / B^T).
    // Math:     out[(r*r2 + j)*r1 + i] = in[(r*r1 + i)*r2 + j].
    pub(super) fn transpose_raw(&self,data : &[f32],batch : &[usize],r1:usize,r2:usize)->Vec<f32>{
        let nb = batch.iter().product::<usize>().max(1);
        let mut output = vec![0.0f32;nb*r2*r1];
        for r in 0..nb{
            for i in 0..r1{
                for j in 0..r2{
                    output[(r*r2+j)*r1+i] = data[(r*r1+i)*r2+j];
                }
            }
        }
        output
    }
    // ---- Mask ----
    /// Apply a causal mask DIRECTLY to a scores matrix [..,T,T] :
    /// out[i,j] = in[i,j] on/below the diagonal , -1e9 above (future position).
    /// Replaces the old "build a constant [T,T] mask node then add it" approach :
    /// no extra constant matrix enters the graph , the mask is just an op on the
    /// scores themselves (QK^T -> mask -> softmax(/sqrt(d_head)) , scale fused into softmax).
    /// Use -1e9 not -inf : (-inf)-(-inf)=NaN inside softmax , -1e9 is safe.
    // Operator: Mask (causal mask applied directly to scores)
    // Purpose:  Set the upper triangle (future positions) of a [..,T,T]
    //           attention score matrix to -1e9, without adding a constant mask
    //           node. -1e9 instead of -inf avoids (-inf)-(-inf)=NaN in softmax;
    //           backward zeroes the gradient at future positions.
    // Math:     M[i,j] = in[i,j] for j <= i; M[i,j] = -1e9 for j > i.
    //           dL/din[i,j] = dL/dM[i,j] * 1_{j<=i}.
    pub fn causal_mask(&mut self,id:ID)->ID{
        let sch = self.nodes[id].schema.clone();
        assert!(sch.len()>=2,"causal_mask needs at least 2 dims (..,T,T)");
        let t = sch[sch.len()-2];//sequence length = second-to-last dim
        let inner = t*t;
        let mut output:Vec<f32> = (*self.nodes[id].data).clone();//owned copy
        for r in 0..output.len(){
            let pos = r%inner;//index inside the trailing [T,T] block
            let i = pos/t;
            let j = pos%t;
            if j>i{ output[r] = -1e9; }//future position
        }
        let i_g = self.nodes[id].is_gard;
        self.push(output,sch,Operation::Mask(id),i_g)
    }
    // ---- SoftMax ----
    //alogritm : exp(Xi-max)/(sigma(exp(Xi-max))) [0,1] , computed on x / sqrt(division)
    //softmax over the LAST dim , leading dims are batch (works for any rank)
    //WHY the scale is fused in : attention always does scores/sqrt(d_head) right
    //before softmax ; keeping Scale as its own op meant an extra [..,T,T] node
    //that nothing else used. Here it is a single multiply by inv = 1/sqrt(division)
    //inside the row loop and the backward just multiplies the softmax jacobian by
    //the same inv (division is a constant).
    // Operator: SoftMax (last-dim softmax with fused scale)
    // Purpose:  Numerically stable softmax over the last dim, fusing the
    //           attention scale 1/sqrt(division) into the same operator to
    //           avoid a separate Scale [..,T,T] node.
    // Math:     inv = 1/sqrt(division), m_i = max_j x_{i,j}:
    //           y_{i,j} = exp((x_{i,j} - m_i)*inv) / sum_k exp((x_{i,k} - m_i)*inv).
    //           Backward: dx_{i,j} = inv * y_{i,j} * (dy_{i,j} - sum_k dy_{i,k} y_{i,k}).
    pub fn softmax(&mut self,id : ID,division:f32)->ID{
        let a = &self.nodes[id].data;
        let sch = self.nodes[id].schema.clone();
        let s2 = sch[sch.len()-1];                   //softmax dim = last
        let s1 = sch.iter().product::<usize>()/s2;   //rows = all leading dims flattened
        let inv = 1.0/division.sqrt();               //scale = 1/sqrt(division) , hoisted
        let mut output: Vec<f32> = vec![0.0;s1*s2];
        for i in 0..s1{
            let a_row = &a[i*s2..(i+1)*s2];
            let max = a_row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            //(x-max)*inv == (x-max)/sqrt(division) , same as scaling first then subtracting max.
            let mut sum = 0.0f32;
            for (o,&x) in output[i*s2..(i+1)*s2].iter_mut().zip(a_row){
                let e = ((x-max)*inv).exp();
                *o = e;
                sum += e;
            }
            let inv_sum = 1.0/sum;
            for o in &mut output[i*s2..(i+1)*s2]{ *o *= inv_sum; }
        }
        let i_g = self.nodes[id].is_gard;
        self.push(output,sch,Operation::SoftMax(id,division),i_g)
    }
    // ---- Add (+ broadcast helpers : sch / decode / pos / reduce) ----
    // Operator: Add (broadcast addition)
    // Purpose:  Right-align broadcast two tensors and add elementwise
    //           (residual connections); backward scatter-adds gradients back
    //           to each input's own shape via reduce_to.
    // Math:     out_sch = broadcast_sch(sch1, sch2),
    //           Y[r] = X1[broadcast_pos(out_sch,sch1,r)] + X2[broadcast_pos(out_sch,sch2,r)];
    //           dX[r_in] = sum_{r: broadcast_pos(out_sch,in_sch,r)=r_in} dY[r].
    pub fn add(&mut self,id1 : ID,id2 : ID)->ID{
        //broadcast : output shape = right-aligned max of both schemas
        let sch1 = self.nodes[id1].schema.clone();
        let sch2 = self.nodes[id2].schema.clone();
        let out_sch = self.broadcast_sch(&sch1,&sch2);
        let t1 = &self.nodes[id1].data;
        let t2 = &self.nodes[id2].data;
        let n = out_sch.iter().product::<usize>().max(1);
        let mut output : Vec<f32> = vec![0.0;n];
        for r in 0..n{
            output[r] = t1[self.broadcast_pos(&out_sch,&sch1,r)] + t2[self.broadcast_pos(&out_sch,&sch2,r)];
        }
        let i_g = self.nodes[id1].is_gard || self.nodes[id2].is_gard;
        self.push(output,out_sch,Operation::Add(id1, id2),i_g)
    }
    //broadcast shape : right align two schemas , take max per dim
    // Operator: broadcast_sch (broadcast shape inference)
    // Purpose:  Right-align two schemas and take the max per dimension;
    //           missing dims become 1, conflicting dims (both != 1 and unequal) panic.
    // Math:     L = max(len1, len2),
    //           out[i] = max( i+len1<L ? 1 : s1[i+len1-L],
    //                         i+len2<L ? 1 : s2[i+len2-L] ).
    fn broadcast_sch(&self,s1 : &[usize],s2 : &[usize])->Vec<usize>{
        let (len1,len2) = (s1.len(),s2.len());
        let tar_len = len1.max(len2);
        let mut output :Vec<usize> = vec![0;tar_len];
        for i in 0..tar_len{
            //right align : write index as i+len-tar_len , never len-tar_len+i
            //(usize subtracts left-to-right , len-tar_len underflows when len<tar_len !)
            let insert_a = if i+len1<tar_len {1} else{s1[i+len1-tar_len]};
            let insert_b = if i+len2<tar_len {1} else{s2[i+len2-tar_len]};
            assert!(insert_a==insert_b || insert_a==1 || insert_b==1,
                "shape conflict : {:?} vs {:?}",s1,s2);
            output[i] = insert_a.max(insert_b);
        }
        output
    }
    //decode a flat position into row-major coords under the given schema
    //shared by broadcast_pos and permute_raw : both decode in OUTPUT space.
    // Operator: decode_pos (row-major flat index -> multi-dim coords)
    // Purpose:  Shared coordinate decoder for broadcast_pos and permute_raw.
    // Math:     coords[k] = floor(pos / prod_{l>k} sch[l]) mod sch[k].
    fn decode_pos(&self,sch : &[usize],pos : usize,coords : &mut [usize]){
        let mut e = pos;
        for i in (0..sch.len()).rev(){
            coords[i] = e % sch[i];
            e /= sch[i];
        }
    }
    //flat pos in OUTPUT space -> flat pos in INPUT tensor space
    //decompose r_pos by OUTPUT shape into coords , broadcast dims (size 1) map to 0
    // Operator: broadcast_pos (output flat index -> input flat index)
    // Purpose:  Decode coords in output space, right-align input dims, and map
    //           broadcast dims (size 1) to coordinate 0.
    // Math:     L = len(out_sch), l = len(in_sch),
    //           coords = decode_pos(out_sch, r_pos),
    //           in_pos = sum_{j=0..l-1} (prod_{m<j} in_sch[m]) *
    //                    (in_sch[j]==1 ? 0 : coords[L-l+j]).
    pub(super) fn broadcast_pos(&self,out_sch : &[usize],in_sch : &[usize],r_pos:usize)->usize{
        let (out_len,in_len) = (out_sch.len(),in_sch.len());
        assert!(in_len<=out_len,"input has more dims than output!!!");
        //1.decompose r_pos into coords in OUTPUT space (row-major , fast dim first)
        let mut coords : Vec<usize> = vec![0;out_len];
        self.decode_pos(out_sch,r_pos,&mut coords);
        //2.right-align input dims , broadcast dim (size 1) always take coord 0
        let mut pos = 0;
        for j in 0..in_len{
            let c = coords[out_len-in_len+j];
            pos = pos*in_sch[j] + if in_sch[j]==1 {0} else {c};
        }
        pos
    }
    //backward of broadcast : scatter-add grad back to input shape
    //every output pos r maps to one input pos , grads landing on same pos are summed
    // Operator: reduce_to (broadcast backward scatter-add)
    // Purpose:  Accumulate output gradients back into the input shape along
    //           broadcast_pos; used by Add / Matmulti backward.
    // Math:     d_in[broadcast_pos(out_sch,in_sch,r)] += d_out[r],
    //           for all r in [0, prod(out_sch)).
    pub(super) fn reduce_to(&self,grad : &[f32],out_sch : &[usize],in_sch : &[usize])->Vec<f32>{
        let n_out = out_sch.iter().product::<usize>().max(1);
        let mut d : Vec<f32> = vec![0.0;in_sch.iter().product()];
        for r in 0..n_out{
            d[self.broadcast_pos(out_sch,in_sch,r)] += grad[r];
        }
        d
    }
    // ---- SwiGLU ----
    /// fused swiglu : swish(gate) * up , both [N,dff] -> [N,dff].
    /// replaces swish + mul (one node instead of two).
    // Operator: SwiGLU (fused Swish-gated linear unit)
    // Purpose:  Merge the FFN's swish(gate) * up into one node; backward
    //           computes both gate and up gradients directly.
    // Math:     sigma(x) = 1/(1+e^{-x}), swish(x) = x * sigma(x):
    //           y = swish(gate) * up;
    //           d_up = dy * swish(gate),
    //           d_gate = dy * up * [sigma(g) + sigma(g)*(1 - sigma(g))*g].
    pub fn swiglu(&mut self, gate: ID, up: ID) -> ID {
        let sch = self.nodes[gate].schema.clone();
        assert_eq!(*self.nodes[up].schema, *sch, "swiglu: gate/up shapes must match");
        let a = &self.nodes[gate].data;
        let b = &self.nodes[up].data;
        let n = a.len();
        let mut output = vec![0.0f32; n];
        for i in 0..n {
            let x = a[i];
            let s = 1.0 / (1.0 + (-x).exp());
            output[i] = x * s * b[i];
        }
        let i_g = self.nodes[gate].is_gard || self.nodes[up].is_gard;
        self.push(output, sch, Operation::SwiGLU(gate, up), i_g)
    }
    // ---- CrossEntropy ----
    ///logits:[N,V] , targets:[N] , output: scalar loss [1]
    ///loss = -mean( log_softmax(logits)[i,targets[i]] )
    // Operator: CrossEntropy (mean cross-entropy loss)
    // Purpose:  Compute scalar loss from [N,V] logits and [N] target ids,
    //           using the log-sum-exp trick for numerical stability.
    // Math:     L = -(1/N) * sum_i log softmax(logits_i)[target_i]
    //           = (1/N) * sum_i [ m_i + ln sum_j exp(z_{i,j} - m_i) - z_{i,target_i} ],
    //           where m_i = max_j z_{i,j};
    //           backward: dL/dz_{i,j} = (softmax(z_i)_j - 1_{j=target_i}) / N.
    pub fn cross_entropy(&mut self,id : ID,targets:Vec<usize>)->ID{
        let a = &self.nodes[id].data;
        let (s1,s2) = (self.nodes[id].schema[0],self.nodes[id].schema[1]);
        assert_eq!(s1,targets.len(),"targets must match batch!!!");
        let mut loss = 0.0f32;
        for i in 0..s1{
            //log-sum-exp trick : log(softmax) = x - max - log(sum(exp(x-max)))
            let row = &a[i*s2..(i+1)*s2];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY,f32::max);
            let sum : f32 = row.iter().map(|x|(x-max).exp()).sum();
            loss += max + sum.ln() - a[i*s2+targets[i]];//-log p(target)
        }
        loss /= s1 as f32;
        let i_g = self.nodes[id].is_gard;
        self.push(vec![loss],vec![1],Operation::CrossEntropy(id,targets),i_g)
    }
}
