//! core_backward.rs -- reverse-mode autodiff and parameter update on the
//! computation graph defined in core_forward.rs.
//! Kept in its own file so the forward operator set and the backward rules
//! stay aligned one-to-one (same `Operation` enum order) without one giant
//! core.rs. `core.rs` re-exports both halves under a single `core` module.

use std::rc::Rc;

use crate::core_forward::{Graph, ID, Operation};

impl Graph {
    // ==================== backward / prune (match arms follow the enum order too) ====================
    fn grad_sum(&mut self,id:ID,grad:Vec<f32>){
        match &mut self.nodes[id].grad {
            Some(g)=> {
                for (g_self,dg) in g.iter_mut().zip(grad.iter()){
                    *g_self += *dg;
                }
            }     
            None=>self.nodes[id].grad = Some(grad),
        }
    }
    // Operator: backward (graph-wide reverse-mode autodiff)
    // Purpose:  Seed the terminal loss node with dL/dL = 1, walk node IDs in
    //           reverse (reverse topological order), dispatch per-operator
    //           local gradients, and accumulate into predecessors via grad_sum
    //           (supports nodes with multiple consumers).
    // Math:     dL/dX_k = sum_{consumer c} (partial c / partial X_k)^T * dL/dY_c;
    //           each operator's local Jacobian is documented in its `backward`
    //           match arm above.
    pub fn backward(&mut self,end_id : ID){
        self.nodes[end_id].grad = Some(vec![1.0]);//the end node,no upper node,so set LOSS = 1,dL/dL=1
        //must go REVERSE : a node's grad is only complete after all its consumers are done
        for id in (0..self.nodes.len()).rev(){
            let grad = match &self.nodes[id].grad {
                Some(g) => g.clone(),
                None =>continue,
            };
            let op =  self.nodes[id].operation.clone();
            match op {
                Operation::Base =>{}
                Operation::Embedding(table,ids)=>{
                    //scatter-add : every row of table pointed by ids receives grad
                    let (v,d_dim) = (self.nodes[table].schema[0],self.nodes[table].schema[1]);
                    let mut d_table:Vec<f32> = vec![0.0;v*d_dim];
                    for (n,&tid) in ids.iter().enumerate(){
                        for k in 0..d_dim{
                            d_table[tid*d_dim+k] += grad[n*d_dim+k];
                        }
                    }
                    self.grad_sum(table,d_table);
                }
                Operation::RMSNormMul(scr,gamma)=>{
                    //forward : y_ij = (x_ij / r_i) * gamma_j , r_i = sqrt(mean(x_i^2)+eps)
                    //let z_ij = x_ij / r_i , dz_j = dy_j*gamma_j
                    //dx_j = dz_j/r - x_j*dot/(r^3*D) , dot = sum_k dz_k*x_k
                    //dgamma_j = sum_i dy_ij * x_ij / r_i
                    let x = &self.nodes[scr].data;
                    let gv = &self.nodes[gamma].data;
                    let (s1,s2) = (self.nodes[scr].schema[0],self.nodes[scr].schema[1]);
                    let epsilon:f32 = 1e-4;
                    let mut dx = vec![0.0f32;s1*s2];
                    let mut dgamma = vec![0.0f32;s2];
                    for i in 0..s1{
                        let x_row = &x[i*s2..(i+1)*s2];
                        let dy_row = &grad[i*s2..(i+1)*s2];
                        let sum_sq : f32 = x_row.iter().map(|v|v*v).sum();
                        let r = ((sum_sq/s2 as f32)+epsilon).sqrt();
                        let inv_r = 1.0/r;
                        let mut dot = 0.0f32;
                        for ((&xj,&dyj),&gj) in x_row.iter().zip(dy_row).zip(gv.iter()){
                            dot += dyj*gj*xj;
                        }
                        let coef = dot/(r*r*r*s2 as f32);
                        for (((o,&xj),&dyj),&gj) in dx[i*s2..(i+1)*s2].iter_mut().zip(x_row).zip(dy_row).zip(gv.iter()){
                            *o = dyj*gj*inv_r - xj*coef;
                        }
                        for ((a,&xj),&dyj) in dgamma.iter_mut().zip(x_row).zip(dy_row){
                            *a += dyj*xj*inv_r;
                        }
                    }
                    self.grad_sum(scr,dx);
                    self.grad_sum(gamma,dgamma);
                }
                Operation::Matmulti(a, b)=>{
                    //C = A@B with batch broadcast : A:[..ba,m,k] B:[..bb,k,n] C:[..bc,m,n]
                    //dA = reduce( dC @ B^T ) , dB = reduce( A^T @ dC )
                    //dC@B^T and A^T@dC ARE matmuls -> reuse mat_mul_raw (no re-implementation)
                    let sch_a = self.nodes[a].schema.clone();
                    let sch_b = self.nodes[b].schema.clone();
                    let sch_c = self.nodes[id].schema.clone();
                    let (m,k) = (sch_a[sch_a.len()-2],sch_a[sch_a.len()-1]);
                    let (_,n) = (sch_b[sch_b.len()-2],sch_b[sch_b.len()-1]);
                    let batch_a : Vec<usize> = sch_a[..sch_a.len()-2].to_vec();
                    let batch_b : Vec<usize> = sch_b[..sch_b.len()-2].to_vec();
                    //A^T : [..ba,k,m] , B^T : [..bb,n,k] (schemas built to match transpose_raw)
                    let at = self.transpose_raw(&self.nodes[a].data,&batch_a,m,k);
                    let mut at_sch = batch_a.clone(); at_sch.extend_from_slice(&[k,m]);
                    let bt = self.transpose_raw(&self.nodes[b].data,&batch_b,k,n);
                    let mut bt_sch = batch_b.clone(); bt_sch.extend_from_slice(&[n,k]);
                    //dA_full = mat_mul_raw( dC[m,n] @ B^T[n,k] ) -> [..bc,m,k] , then reduce to A
                    let (da_full,da_sch) = self.mat_mul_raw(&grad,&sch_c,&bt,&bt_sch);
                    let da = self.reduce_to(&da_full,&da_sch,&sch_a);
                    self.grad_sum(a,da);
                    //dB_full = mat_mul_raw( A^T[k,m] @ dC[m,n] ) -> [..bc,k,n] , then reduce to B
                    let (db_full,db_sch) = self.mat_mul_raw(&at,&at_sch,&grad,&sch_c);
                    let db = self.reduce_to(&db_full,&db_sch,&sch_b);
                    self.grad_sum(b,db);
                }
                Operation::Reshape(scr)=>{
                    //reshape is a view : flat data unchanged , grad passes through
                    self.grad_sum(scr, grad);
                }
                Operation::Permute(scr,order)=>{
                    //backward of a permute = permute by the INVERSE order
                    //forward : out dim i = in dim order[i] ; backward : in dim order[i] = out dim i
                    let in_sch = self.nodes[scr].schema.clone();
                    let out_sch : Vec<usize> = order.iter().map(|&d| in_sch[d]).collect();
                    //inverse order : inv[order[i]] = i
                    let mut inv = vec![0usize;order.len()];
                    for i in 0..order.len(){ inv[order[i]] = i; }
                    //grad has out_sch shape , permute back to in_sch
                    let d = self.permute_raw(&grad,&out_sch,&in_sch,&inv);
                    self.grad_sum(scr,d);
                }
                Operation::RoPe(scr,dim)=>{
                    //forward : y = R(pos)*x per pair , R orthogonal
                    //backward = R^T = inverse rotation (flip sin sign)
                    //dx0 = dy0*cos + dy1*sin , dx1 = -dy0*sin + dy1*cos
                    let sch = self.nodes[scr].schema.clone();
                    let t = sch[sch.len()-2];
                    let base:f32 = 10000.0;
                    let len :usize= sch.iter().product();
                    let mut dy:Vec<f32> = vec![0.0;len];
                    for r in (0..len).step_by(2){
                        let pos = (r / dim) % t;
                        let i = (r % dim) / 2;
                        let theta:f32 = base.powf(-(2.0*i as f32)/(dim as f32));
                        let angle = pos as f32 * theta;
                        let (cos,sin) = (angle.cos(),angle.sin());
                        dy[r]   = grad[r]*cos + grad[r+1]*sin;
                        dy[r+1] = -grad[r]*sin + grad[r+1]*cos;
                    }
                    self.grad_sum(scr, dy);
                }
                Operation::Transpose(scr)=>{
                    //input [..,r1,r2] , grad in [..,r2,r1] , transpose last two dims back
                    let sch = self.nodes[scr].schema.clone();
                    let (r1,r2) = (sch[sch.len()-2],sch[sch.len()-1]);
                    let batch : Vec<usize> = sch[..sch.len()-2].to_vec();
                    let d = self.transpose_raw(&grad,&batch,r2,r1);
                    self.grad_sum(scr, d);
                }
                Operation::Mask(scr)=>{
                    //forward : out=in on/below diag , out=-1e9 (constant) above
                    //backward : pass grad where j<=i , zero where j>i (future is constant)
                    let sch = self.nodes[id].schema.clone();//output shape == input shape
                    let t = sch[sch.len()-2];
                    let inner = t*t;
                    let mut d = vec![0.0f32;grad.len()];
                    for r in 0..grad.len(){
                        let pos = r%inner;
                        let i = pos/t;
                        let j = pos%t;
                        if j<=i{ d[r] = grad[r]; }
                    }
                    self.grad_sum(scr,d);
                }
                Operation::SoftMax(scr,division)=>{
                    //forward : y = softmax(x / sqrt(division)) -> y_i = exp((x_i-m)*inv)/sum , inv = 1/sqrt(division)
                    //chain rule : dL/dx_i = inv * y_i * (dy_i - sum_j(dy_j*y_j))
                    //the inv factor is the only thing the fused Scale adds to the usual softmax backward
                    //s MUST be THIS node's data (probabilities in [0,1]) , NOT the input scores!
                    let s = &self.nodes[id].data;
                    let sch = self.nodes[id].schema.clone();
                    let s2 = sch[sch.len()-1];
                    let s1 = sch.iter().product::<usize>()/s2;
                    let inv = 1.0/division.sqrt();
                    let mut d:Vec<f32> = vec![0.0;s1*s2];
                    for i in 0..s1{
                        let dot : f32 = (0..s2).map(|j|s[i*s2+j]*grad[i*s2+j]).sum();
                        for j in 0..s2{
                            d[i*s2+j] = s[i*s2+j]*(grad[i*s2+j]-dot)*inv;
                        }
                    }
                    self.grad_sum(scr,d);
                }
                Operation::Add(scr1, scr2) =>{
                    //broadcast backward : reduce grad back to each input's own shape
                    //broadcast dims are summed (scatter-add via reduce_to)
                    let out_sch = self.nodes[id].schema.clone();
                    let sch1 = self.nodes[scr1].schema.clone();
                    let sch2 = self.nodes[scr2].schema.clone();
                    let d1 = self.reduce_to(&grad,&out_sch,&sch1);
                    let d2 = self.reduce_to(&grad,&out_sch,&sch2);
                    self.grad_sum(scr1,d1);
                    self.grad_sum(scr2,d2);
                }
                Operation::SwiGLU(gate,up)=>{
                    //forward : y = swish(gate) * up
                    //d_up = dy * swish(gate)
                    //d_gate = dy * up * swish'(gate)
                    let g = &self.nodes[gate].data;
                    let u = &self.nodes[up].data;
                    let n = grad.len();
                    let mut dg = vec![0.0f32;n];
                    let mut du = vec![0.0f32;n];
                    for i in 0..n{
                        let x = g[i];
                        let s = 1.0/(1.0+(-x).exp());
                        let sw = x*s;
                        du[i] = grad[i]*sw;
                        dg[i] = grad[i]*u[i]*(s + s*(1.0-s)*x);
                    }
                    self.grad_sum(gate,dg);
                    self.grad_sum(up,du);
                }
                Operation::CrossEntropy(scr,targets)=>{
                    //dlogits = (softmax(logits) - one_hot(target)) / N
                    let a = &self.nodes[scr].data;
                    let (s1,s2) = (self.nodes[scr].schema[0],self.nodes[scr].schema[1]);
                    let mut d:Vec<f32> = vec![0.0;s1*s2];
                    for i in 0..s1{
                        let row = &a[i*s2..(i+1)*s2];
                        let max = row.iter().cloned().fold(f32::NEG_INFINITY,f32::max);
                        let sum : f32 = row.iter().map(|x|(x-max).exp()).sum();
                        for j in 0..s2{
                            let p = (row[j]-max).exp()/sum;
                            d[i*s2+j] = if j==targets[i] { p-1.0 } else { p };
                            d[i*s2+j] /= s1 as f32;
                        }
                    }
                    self.grad_sum(scr,d);
                }
            }
        }
    }
    //after one training step : drop all non-Base (activation) nodes to free memory,
    //and clear the Base (param) grads so the next backward starts fresh.
    //Base nodes keep their RELATIVE order , so the optimizer's per-ordinal moment
    //state stays valid across the index shift that retain causes.
    // Operator: prune_after_step (post-step activation cleanup)
    // Purpose:  Drop all non-Base activation nodes to free memory and clear
    //           Base grads; Base nodes keep their relative order, so parameter
    //           IDs and the optimizer's ordinal state stay valid.
    // Math:     nodes <- [n in nodes | n.operation = Base],
    //           and for all Base n: n.grad <- None.
    pub fn prune_after_step(&mut self){
        self.nodes.retain_mut(|node|{
            if matches!(node.operation,Operation::Base){
                node.grad = None;   //clear param grad (grad_sum would accumulate)
                true                //keep the param
            } else {
                false               //drop the activation node
            }
        });
    }
}

///SGD : fixed learning rate , no momentum / no weight decay / no schedule.
///w <- w - lr * g  for every Base param that has a grad.
pub struct SGD{
    lr:f32,
}
impl SGD{
    pub fn new(lr:f32)->Self{
        SGD { lr }
    }
    // Operator: SGD::step (stochastic gradient descent update)
    // Purpose:  Fixed learning rate, no momentum / weight decay / schedule;
    //           update every Base parameter with a grad in place. The grad is
    //           kept (cleared by prune_after_step before the next backward).
    // Math:     w <- w - eta * g, eta = lr (constant).
    pub fn step(&mut self,graph:&mut Graph){
        let lr = self.lr;
        for node in graph.nodes.iter_mut(){
            if matches!(node.operation,Operation::Base){
                if let Some(g) = node.grad.take(){
                    let data = Rc::make_mut(&mut node.data);
                    for (d,&gi) in data.iter_mut().zip(g.iter()){
                        *d -= lr*gi;
                    }
                    node.grad = Some(g);
                }
            }
        }
    }
}

