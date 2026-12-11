use crate::Result;
use glam::{DVec3, IVec3};
use voxel::Symbol;
use super::{orig_tests, selftest};
use super::oracle::{Oracle, Ray, Bvh};

#[derive(Clone)]
struct Case {
    name: &'static str,
    rule: &'static str,
    cells: Vec<(IVec3,u16)>,
    eye: DVec3,
    dir: DVec3,
    right: DVec3,
    down: DVec3,
    expected: Option<(f64,u8,u8,[i32;3])>,
    note: &'static str,
}

fn ray(eye:DVec3,dir:DVec3)->Ray {
    let dir=dir.normalize();
    let right=if dir.cross(DVec3::Z).length_squared()>0. {dir.cross(DVec3::Z).normalize()} else {DVec3::X};
    Ray{eye,dir,right,down:dir.cross(right)}
}

pub fn run(args:&[String])->Result<()> {
    let root=super::opt(args,"--out").map(std::path::PathBuf::from)
        .unwrap_or_else(||super::repo_root().join("reports/e1-truth-20261210/cases"));
    std::fs::create_dir_all(&root)?;
    let full=Symbol::new(1,7).0;
    let ramp=Symbol::new(2,5).0;
    let inner=Symbol::new(18,9).0;
    let cases=vec![
        Case{name:"inner_corner_reentry",rule:"R2 同格出实后再入",cells:vec![(IVec3::ZERO,inner)],eye:DVec3::new(1.,0.,0.75),dir:DVec3::new(-1.,1.,0.),right:DVec3::X,down:DVec3::Y,expected:Some((0.75,9,6,[0,0,0])),note:"t=0.25 离开，t=0.75 再入；不是格两端 inside"},
        Case{name:"negative_ortho_zero",rule:"R4/R5 负坐标、零分量",cells:vec![(IVec3::new(-1,-1,-1),full)],eye:DVec3::new(-0.5,3.,-0.5),dir:-DVec3::Y,right:DVec3::X,down:DVec3::Z,expected:Some((3.,7,3,[-1,-1,-1])),note:"正交平行面零分量不跳过，face=+Y"},
        Case{name:"near_clipped_solid",rule:"R3/R5 近裁在实心内",cells:vec![(IVec3::new(-1,-1,-1),full)],eye:DVec3::new(-0.75,-0.625,-1.208001),dir:DVec3::Z,right:DVec3::X,down:DVec3::Y,expected:Some((0.208001,7,4,[-1,-1,-1])),note:"近平面切内部后首个入射面，不画出口"},
        Case{name:"eye_inside_uniform",rule:"R3 眼在 Full 内",cells:vec![(IVec3::ZERO,full),(IVec3::new(2,0,0),Symbol::new(1,5).0)],eye:DVec3::new(0.5,0.5,0.5),dir:DVec3::X,right:DVec3::Y,down:DVec3::Z,expected:Some((1.5,5,0,[2,0,0])),note:"不画 x=1 出口，报下一实体入射 x=2"},
        Case{name:"eye_inside_slope",rule:"R3 眼在坡内",cells:vec![(IVec3::ZERO,ramp),(IVec3::new(-2,0,0),Symbol::new(1,7).0)],eye:DVec3::new(0.25,0.125,0.5),dir:-DVec3::X,right:DVec3::Y,down:DVec3::Z,expected:Some((1.25,7,1,[-2,0,0])),note:"坡内不画出口，报下一格入射"},
        Case{name:"full_next_to_slope",rule:"R1/R5 Full 贴半坡",cells:vec![(IVec3::new(-1,0,0),ramp),(IVec3::new(-2,0,0),full)],eye:DVec3::new(0.25,0.125,0.5),dir:-DVec3::X,right:DVec3::Y,down:DVec3::Z,expected:Some((0.75,5,6,[-1,0,0])),note:"更近坡面 t=.75 先于 Full 入射 t=1.25"},
        Case{name:"contact_cancellation",rule:"R1 接触面抵消",cells:vec![(IVec3::ZERO,full),(IVec3::new(1,0,0),Symbol::new(1,5).0)],eye:DVec3::new(-1.5,0.5,0.5),dir:DVec3::X,right:DVec3::Y,down:DVec3::Z,expected:Some((1.5,7,0,[0,0,0])),note:"仅首个 -X 面，x=1 接触面不是外表面"},
        Case{name:"top_left_shared_edge",rule:"R4 字典序微扰共享棱",cells:vec![(IVec3::ZERO,full),(IVec3::new(0,1,0),Symbol::new(1,5).0)],eye:DVec3::new(-1.5,1.,0.5),dir:DVec3::X,right:DVec3::Y,down:DVec3::Z,expected:Some((1.5,5,0,[0,1,0])),note:"精确 y=1 边；+epsilon right=+Y 决定归属"},
        Case{name:"cross_brick_edge",rule:"R5 负坐标跨砖擦棱",cells:vec![(IVec3::new(-9,-1,-1),full),(IVec3::new(-1,0,0),Symbol::new(1,5).0)],eye:DVec3::new(-10.5,0.,0.5),dir:DVec3::X,right:DVec3::Y,down:DVec3::Z,expected:Some((9.5,5,0,[-1,0,0])),note:"负整数格边界与跨 4³ 砖；y=0 的 top-left 选 -Y 邻格"},
        Case{name:"axis_aligned_grazing",rule:"R4/R5 整数格面推进",cells:vec![(IVec3::ZERO,full)],eye:DVec3::new(-1.5,0.,0.5),dir:DVec3::X,right:DVec3::Y,down:DVec3::Z,expected:Some((1.5,7,0,[0,0,0])),note:"轴对齐射线，top-left 决定 y=0 侧"},
    ];
    let mut out=String::from("name\trule\tnote\teye\tdir\tright\tdown\texpected_(t,material,face,voxel)\toracle\tbvh\toriginal_reference_bits_equal\tstatus\n");
    let mut fail=0;
    for c in cases {
        let model=selftest::model(&c.cells)?;
        let o=Oracle::new(&model.snapshot());let bvh=Bvh::build(&o.0);
        let r=Ray{eye:c.eye,dir:c.dir,right:c.right,down:c.down};
        let h=o.trace_full(&r);let b=o.trace_bvh(&bvh,&r);
        let actual=h.map(|h|(h.t,h.sample.material,h.sample.face,h.sample.voxel.unwrap().to_array()));
        let orig=orig_tests::one(&model.snapshot(),r.eye,r.dir,r.right,r.down);
        let orig_bits=h.map(|h|(h.sample.depth.to_bits(),h.sample.material,h.sample.face,h.sample.voxel.unwrap().to_array(),[h.sample.normal.x.to_bits(),h.sample.normal.y.to_bits(),h.sample.normal.z.to_bits()]));
        let same=actual==b.map(|h|(h.t,h.sample.material,h.sample.face,h.sample.voxel.unwrap().to_array())) && orig==orig_bits;
        let expected_ok=match (c.expected,actual) {
            (None,None)=>true,
            (Some(e),Some(a))=>(e.0-a.0).abs()<1e-10&&e.1==a.1&&e.2==a.2&&e.3==a.3,
            _=>false,
        };
        let ok=expected_ok && same;
        if !ok {fail+=1;}
        let e=c.expected.map_or("miss".into(),|x|format!("{x:?}"));
        let a=actual.map_or("miss".into(),|x|format!("{x:?}"));
        out.push_str(&format!("{}\t{}\t{}\t{:.17?}\t{:.17?}\t{:.17?}\t{:.17?}\t{e}\t{a}\t{a}\t{}\t{}\n",c.name,c.rule,c.note,c.eye,c.dir,c.right,c.down,orig==orig_bits,if ok{"PASS"}else{"FAIL"}));
        println!("{} {} expected={} actual={} original_reference={}",c.name,if ok{"PASS"}else{"FAIL"},e,a,orig==orig_bits);
    }
    // 两实体完全重叠：固定 entity 序号独立于空间 t，不能用候选输出反推。
    let grid=super::Grid{min:IVec3::ZERO,max:IVec3::ZERO,symbols:vec![full]};
    let pose=bootstarp_render::scene::RigidPose::new(DVec3::ZERO,glam::DQuat::IDENTITY).unwrap();
    let entities=super::build_entities(&[grid.clone(),grid],&[pose,pose])?;
    let m=crate::scene::METERS_PER_VOXEL;
    let eye=DVec3::new(-1.5,0.5,0.5)*m;
    let projection=glam::DMat4::from_cols(glam::DVec4::X,glam::DVec4::Y,
        glam::DVec4::Z/(512.-0.025),glam::DVec4::new(0.,0.,512./(512.-0.025),1.));
    let view=super::ViewRec{
        vp:projection*glam::dcamera::rh::view::look_at_mat4(eye,eye+DVec3::X,DVec3::Z),eye,forward:DVec3::X,right:DVec3::Y,up:DVec3::Z,
        near:0.025,far:512.,fov_y:0.,ortho_height:4.*m,width:4,height:4,
    };
    let basis=super::ViewBasis::new(&view);
    let p=super::truth_pixel(&entities,&basis,&view,1,1);
    let ok=p.status==2&&p.entity==0&&(p.t_m-1.5*m).abs()<1e-14&&p.face==0&&p.voxel==[0,0,0]&&(p.flags&super::F_ALT_NEAR)!=0;
    if !ok {fail+=1;}
    out.push_str(&format!("entity_tie\tR4 固定实体序\t两实体相同 pose/grid，t=1.5 vox 完全相等，entity0 胜，status2/alt_near\tortho eye={eye:?}\t+X\t+Y\t+Z\tentity0,t=1.5,face0\t{p:?}\tsame\tn/a\t{}\n",if ok{"PASS"}else{"FAIL"}));
    let mirrored=selftest::model(&[(IVec3::ZERO,full)])?;
    let mo=Oracle::new(&mirrored.snapshot());let mb=Bvh::build(&mo.0);
    for (name,eye,dir,face) in [("octant_px_positive",DVec3::new(-1.5,0.5,0.5),DVec3::X,0),("octant_px_negative",DVec3::new(2.5,0.5,0.5),-DVec3::X,1)] {
        let r=Ray{eye,dir,right:DVec3::Y,down:DVec3::Z};
        let h=mo.trace_full(&r);let b=mo.trace_bvh(&mb,&r);
        let good=h.is_some_and(|h|(h.t-1.5).abs()<1e-12&&h.sample.face==face&&h.sample.voxel==Some(IVec3::ZERO))&&
            b.is_some_and(|h|(h.t-1.5).abs()<1e-12&&h.sample.face==face);
        if !good {fail+=1;}
        out.push_str(&format!("{name}\tR5 跨八分体相邻像素\t同一 Full 两侧符号镜像，t=1.5，face={face}\t{eye:?}\t{dir:?}\t+Y\t+Z\tt=1.5,face{face}\t{h:?}\t{b:?}\tn/a\t{}\n",if good{"PASS"}else{"FAIL"}));
    }
    std::fs::write(root.join("cases.tsv"),out)?;
    if fail!=0 {return Err(format!("{fail} adversarial cases failed").into());}
    Ok(())
}
