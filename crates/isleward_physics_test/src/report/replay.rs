use super::{Case, Checks, Frame, Path, fs, generated, variation};
use isleward_physics::{Body, solver::ContactDiagnostic};

pub struct ReplayFrame {
    pub bodies: Vec<Body>,
    pub contacts: Vec<ContactDiagnostic>,
}

pub struct Replay {
    pub id: &'static str,
    pub params: String,
    pub frames: Vec<ReplayFrame>,
    pub failure: Option<(usize, String)>,
}

pub(super) fn read(path: &Path) -> Result<(String, String), String> {
    let input = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let fields = input.trim_end_matches('\n').split('\t').collect::<Vec<_>>();
    let ["pvs-v1", id, params] = fields[..] else {
        return Err("invalid replay".into());
    };
    Ok((id.to_owned(), params.to_owned()))
}

pub(super) fn generated_case(id: &str, params: &str) -> Result<Option<Case>, String> {
    match id {
        generated::ID => Ok(Some(generated::Sample::parse(params)?.case())),
        variation::ID => Ok(Some(variation::Sample::parse(params)?.case())),
        _ => Ok(None),
    }
}

pub(super) fn record(frames: &mut Vec<ReplayFrame>, tick: usize, frame: &Frame) {
    if frames.is_empty() {
        frames.push(ReplayFrame {
            bodies: frame.before.clone(),
            contacts: Vec::new(),
        });
    }
    assert_eq!(frames.len(), tick);
    frames.push(ReplayFrame {
        bodies: frame.after.clone(),
        contacts: frame.contacts.clone(),
    });
}

pub fn replay(path: &Path) -> Result<Replay, String> {
    let (id, params) = read(path)?;
    let case = generated_case(&id, &params)?
        .or_else(|| Some(variation::overhang()).filter(|c| c.id == id && c.params == params))
        .or_else(|| {
            let mut cases = Vec::new();
            crate::traverse::bearing::register(&mut cases);
            crate::pendulum::register(&mut cases);
            cases.into_iter().find(|c| c.id == id && c.params == params)
        })
        .ok_or_else(|| format!("不支持的工坊回放或参数错误 {id} {params}"))?;
    let checks = case.evaluate(Checks {
        playback: Some(Vec::new()),
        ..Checks::default()
    });
    let frames = checks.playback.unwrap();
    let failure = checks.first.or(checks.undecided);
    if frames.is_empty() || checks.tick + 1 != frames.len() {
        return Err(failure.unwrap_or_else(|| "回放缺少权威刻".to_owned()));
    }
    Ok(Replay {
        id: case.id,
        params,
        frames,
        failure: failure.map(|reason| (checks.focus, reason)),
    })
}
