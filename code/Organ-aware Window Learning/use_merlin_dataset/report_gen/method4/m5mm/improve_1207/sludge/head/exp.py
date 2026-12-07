import sys; sys.argv=sys.argv[:1]+sys.argv[1:]
exec(open("/mnt/home/tony.tu/Tony/merlin_m4/sludge_improve/head/heads.py").read())
STAGE=sys.argv[1] if len(sys.argv)>1 else "oof"
final_names=sys.argv[2].split(",") if len(sys.argv)>2 else []
gbtok=blk(["o_gallbladder"]); ustone=blk(["u_gallstones"])
base=np.concatenate([gbtok,ustone],1)
# u_gallstones slot layout: 7 windows x (mean,max) -> 14 ; regions pooled already
huc=[c for c in hu.columns if c not in("gb_n","core_n","err")]
H=hu[huc].values.astype(np.float32)
H2=np.concatenate([H,np.isnan(H).any(1,keepdims=True)],1)
gsc=gs[:,None].astype(np.float32)
nogb=(absent_lab==1)|(hu.gb_n.values<30)|np.isnan(hu.gb_n.values)
S={
 "base_C0.01":(base,lambda:EmbLR(0.01),None),
 "a_gbtok_only_C0.01":(gbtok,lambda:EmbLR(0.01),None),
 "a_gbtok_only_C0.003":(gbtok,lambda:EmbLR(0.003),None),
 "a_ustone_only_C0.01":(ustone,lambda:EmbLR(0.01),None),
 "base_C0.003":(base,lambda:EmbLR(0.003),None),
 "base_C0.001":(base,lambda:EmbLR(0.001),None),
 "b_hu_LR_C0.1":(H,lambda:Tab(0.1),None),
 "b_hu_LR_C0.01":(H,lambda:Tab(0.01),None),
 "b_hu_HGB":(H,lambda:HGB(max_depth=3,learning_rate=0.05,max_iter=150,min_samples_leaf=40,l2_regularization=1.0),None),
 "b_hu_HGB_gs":(np.concatenate([H,gsc],1),lambda:HGB(max_depth=3,learning_rate=0.05,max_iter=150,min_samples_leaf=40,l2_regularization=1.0),None),
 "c_excl_absent_base":(base,lambda:EmbLR(0.01),nogb),
 "c_excl_absent_gbtok":(gbtok,lambda:EmbLR(0.01),nogb),
 "c_excl_absent_hu_HGB":(H,lambda:HGB(max_depth=3,learning_rate=0.05,max_iter=150,min_samples_leaf=40,l2_regularization=1.0),nogb),
 "e_gs_only":(gsc,lambda:Tab(1.0),None),
 "e_hu_plus_gs_LR":(np.concatenate([H,gsc],1),lambda:Tab(0.03),None),

 "base_C0.0003":(base,lambda:EmbLR(0.0003),None),
 "base_C0.0001":(base,lambda:EmbLR(0.0001),None),
 "a_gbtok_only_C0.001":(gbtok,lambda:EmbLR(0.001),None),
 "a_gbtok_only_C0.0003":(gbtok,lambda:EmbLR(0.0003),None),

 "base_C0.00003":(base,lambda:EmbLR(0.00003),None),
 "base_C0.00001":(base,lambda:EmbLR(0.00001),None),
 "base_C0.000003":(base,lambda:EmbLR(0.000003),None),
 "base_C0.000001":(base,lambda:EmbLR(0.000001),None),
}
if STAGE=="oof3": S={k:v for k,v in S.items() if k in ("base_C0.00003","base_C0.00001","base_C0.000003","base_C0.000001")}
if STAGE=="oof2": S={k:v for k,v in S.items() if k in ("base_C0.0003","base_C0.0001","a_gbtok_only_C0.001","a_gbtok_only_C0.0003")}
rows=[]
for k,(X,mk,ex) in S.items():
    if STAGE=="final" and k not in final_names: continue
    rows.append(run(k,X,mk,ex,final=(STAGE=="final")))
pd.DataFrame(rows).to_csv(OUT/f"results_{STAGE}.csv",index=False,float_format="%.4f")
