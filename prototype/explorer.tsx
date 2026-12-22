import { createSignal, onCleanup } from "solid-js"
import type { JSX } from "@solidjs/web"
import { labels, steps, pos, tracks, demoExperts, roles, tensors, source, ascend, pressed } from "./layer"
import { AttentionGrid, Bundle, Column, ExpertGrid, HashBank, Icon, MiniFlow, Positions, Projections } from "./visuals"

type Nav = { step:number, go:(n:number)=>void }

function Spine(p:Nav & {stream:number}) {
  return <section class="spine pane" aria-label="Layer 14 计算顺序">
    <div class="cap">L13 <span>·</span> 4 × 5120</div>
    <div class="sequence">
      {[0,1,2,3,4,5,6].map(i=><div class={`row r${i} ${steps[i][0]}`}>
        {i===1||i===4 ? <div class="bypass">{tracks.map(t=><i style={{inset:`${t*3}px 0 ${t*3}px ${t*3}px`,opacity:t===p.stream?1:.4}}/>)}</div>:null}
        <button class="node" aria-pressed={pressed(i===p.step)} onClick={()=>p.go(i)}>
          <strong>{steps[i][1]}</strong>
          {steps[i][0]!=="mhc" && <span>{steps[i][2]}</span>}
        </button>
      </div>)}
    </div>
    <div class="cap">L15 <span>·</span> 4 × 5120</div>
  </section>
}

function Block(p:Nav & {at:number,meta:string,children:JSX.Element}) {
  const kind = steps[p.at][0]
  const active = () => steps[p.step][0]===kind
  return <section class={`block pane ${kind} ${active()?"active":""}`} onClick={e=>{
    if (!(e.target as Element).closest("button")) p.go(p.at)
  }}>
    <button class="blockHead" aria-pressed={pressed(active())} onClick={()=>p.go(p.at)}>
      <span class="dot"/><b>{labels[kind][0]}</b><span class="subtitle">{labels[kind][1]}</span>
      <span class="meta">{p.meta}</span><Icon name="next"/>
    </button>
    <div class="picture">{p.children}</div>
  </section>
}

function Facts(p:{rows:string[][]}) {
  return <dl>{p.rows.map(([key,value])=><div><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
}

function Fusion(p:{step:number}) {
  return <div class="fusion">
    <h4>vLLM Ascend</h4>
    {p.step===0 ? <>
      <p>Engram Gate 分派优先检查 HBM。</p>
      <Facts rows={[["Packed + HBM 权重","HBM Gate"],["A3 · 有旋转","Rotated Gate"],["A5 · 无旋转","Unrotated Gate"]]}/>

    </> : <p>Mega-mHC 融合发生在两个子层的交界处。</p>}
    {["L13 FFN → L14 Attention","L14 Attention → L14 FFN","L14 FFN → L15 Attention"].map((label,i)=>
      <div class={i===(p.step<=1?0:p.step>=5?2:1)?"boundary current":"boundary"}>
        <strong>{label}</strong><p>{i===0?"已阻断 · Engram 须先更新残差":"待判断 · 检查 BF16、设备与 DeepGEMM 等条件"}</p>
      </div>)}
    <small>仅作静态分析，无法确认实际内核调用。</small>
  </div>
}

export function Explorer() {
  const [step,setStep]=createSignal(0)
  const [tab,setTab]=createSignal(0)
  const [token,setToken]=createSignal(2)
  const [stream,setStream]=createSignal(2)
  const [gram,setGram]=createSignal(1)
  const [mask,setMask]=createSignal(true)
  const [kind,setKind]=createSignal(0)
  const [expert,setExpert]=createSignal(demoExperts[2][0])
  const [playing,setPlaying]=createSignal(false)
  const [sheet,setSheet]=createSignal(false)
  const compact=window.matchMedia("(max-width: 960px)")
  let timer:ReturnType<typeof setInterval> | undefined
  const part=()=>steps[step()][0]
  const stop=()=>{clearInterval(timer);setPlaying(false)}
  function show(n:number){
    stop()
    setStep(n)
    if (compact.matches) setSheet(false)
  }
  function inspect(n:number){
    show(n)
    setSheet(compact.matches)
  }
  function focus(n:number){
    inspect(n)
    setTab(0)
  }
  function play(){
    if (playing()) return stop()
    setTab(0)
    setSheet(false)
    if(step()===6) setStep(0)
    setPlaying(true)
    timer=setInterval(()=>{
      if(step()===5) stop()
      setStep(i=>Math.min(i+1,6))
    },2200)
  }
  onCleanup(()=>clearInterval(timer))
  function chooseToken(i:number){
    setToken(i)
    setExpert(demoExperts[i][0])
  }
  function reset(){
    show(0);setTab(0);chooseToken(2);setGram(1);setStream(2);setMask(true);setKind(0);setSheet(false)
  }
  const wanted=()=>demoExperts[token()].includes(expert())
  const formula=()=>[
    mask()?"x′ⱼ = xⱼ + gateⱼ · V":"gate = 0   →   x′ = x",
    "", "KV = [window ; compressed]", "", "",
    "y = Σ wᵢ · Eᵢ(x) + shared(x)", ""
  ][step()] || ([1,4].includes(step())?"h = RMSNorm(Σ preᵢ · xᵢ)":`yⱼ = Σ xᵢ · Cᵢⱼ + postⱼ · z`)
  const evidence=()=>tab()!==2?source+steps[step()][4]:ascend+(part()==="engram"?"engram/layer.py#L72-L106":"model.py#L1317-L1375")
  const selectExpert=(i:number)=>{setExpert(i);focus(5)}
  const selectColumn=(i:number)=>{setStream(i);focus(step()>=4?6:3)}
  const activeStep=()=>part()==="mhc"?step():1
  return <div class="explorer" data-play={playing()?"on":"off"} onKeyDown={e=>{if(e.key==="Escape"){stop();setSheet(false)}}}>
    <header>
      <div class="bar wrap">
        <div class="logo flex items-center gap-2">
          <svg width="28" height="30" viewBox="0 0 32 32" aria-hidden="true">{tracks.map(i=>
            <path d={`M1 ${14+i*5}C15 ${14+i*5} 14 ${3+i*5} 31 ${3+i*5}`} stroke="var(--primary)" stroke-width="3" fill="none"/>)}</svg>
          LLMInside
        </div>
        <div class="modelName">DeepSeek-V4.1-Flash</div>
        <div class="controls flex items-center gap-1">
          <button title="重置" aria-label="重置" onClick={reset}><Icon name="reset"/></button>
          <button aria-label="上一步" disabled={step()===0} onClick={()=>show(step()-1)}><Icon name="back"/></button>
          <span>{step()+1} / 7</span>
          <button aria-label="下一步" disabled={step()===6} onClick={()=>show(step()+1)}><Icon name="next"/></button>
          <button class="play" onClick={play}><Icon name={playing()?"pause":"play"}/>{playing()?"暂停演示":"逐步演示"}</button>
        </div>
      </div>
    </header>
    <main class="wrap">
      <div class="context">
        <h1>Layer 14</h1>
        <span class="contextNote">Decoder <em>·</em> 4 streams <em>·</em> d = 5120</span>
        <div class="samples"><span>示例 Token</span>{tracks.map(i=>
          <button aria-pressed={pressed(i===token())} onClick={()=>chooseToken(i)}>{pos(i)}</button>)}</div>
      </div>
      <div class="workspace">
        <Spine step={step()} stream={stream()} go={inspect}/>
        <div class="cards">
          <Block step={step()} go={inspect} at={0} meta="3 × 8 heads · 256 dim">
            <HashBank value={gram()} sample={token()} pick={i=>{setGram(i);focus(0)}}/>
            <Icon name="arrow"/>
            <div class="projection"><div class="lookup">{tracks.map(i=><i class={i===stream()?"hot":""}/>)}</div>
              <span>Lookup</span><small>24 × 256</small></div>
            <Icon name="arrow"/>
            <div class="projection"><div class="wkv">{tracks.map(()=><i/>)}<i/></div><span>Wkv</span><small>4K + 1V</small></div>
            <Bundle stream={stream()} off={!mask()}/>
          </Block>
          <Block step={step()} go={inspect} at={activeStep()} meta="4 streams · 20 iters">
            <MiniFlow stream={stream()} step={step()} go={inspect}/>
            <div class="projection"><Column value={stream()} pick={selectColumn}/><small>comb</small></div>
          </Block>
          <Block step={step()} go={inspect} at={2} meta="64 Q · 1 KV · 512 dim">
            <AttentionGrid sample={token()} kind={kind()} choose={i=>{setKind(i);focus(2)}}/>
            <div class="spec">
              <Facts rows={[["压缩比","2 : 1"],["Indexer","32 × 128"],["复用层","L15–19"]]}/>
            </div>
          </Block>
          <Block step={step()} go={inspect} at={5} meta="384 experts · Top-6 + 1">
            <div class="pool"><ExpertGrid value={expert()} sample={token()} pick={selectExpert}/>
              <div><span>+</span><button title="共享专家" aria-label="共享专家" aria-pressed={pressed(expert()===384)} onClick={()=>selectExpert(384)}/><small>shared</small></div>
            </div>
            <div class="expertWeights"><Projections/><small>SwiGLU · 2304</small></div>
          </Block>
        </div>
        {sheet() && <button class="scrim" aria-label="关闭" onClick={()=>setSheet(false)}/>}
        <aside class={`inspector pane ${part()} ${sheet()?"sheet":""}`} aria-label="机制详情">
          <nav>{["机制","张量","融合"].map((label,i)=><button aria-pressed={pressed(tab()===i)} onClick={()=>{stop();setTab(i)}}>{label}</button>)}
            <button class="closeSheet" aria-label="关闭详情" onClick={()=>setSheet(false)}><Icon name="close"/></button>
          </nav>
          <div class="reading" aria-live="polite">
            <div class="eyeline">{labels[part()][2]} <span>0{step()+1} / 07</span></div>
            <h2>{steps[step()][1]}</h2>
            {tab()===2 ? <Fusion step={step()}/> : tab()===1 ? <>
              <p>单个 Token 的逻辑维度，省略批次和序列轴。</p><Facts rows={tensors[part()]}/>
              <h4>计算关系</h4><code>{formula()}</code>
            </> : <>
              <p>{steps[step()][3]}</p>
              {part()==="engram" && <>
                <h4>N-gram 查表</h4>
                <div class="options">{[2,3,4].map((n,i)=><button aria-pressed={pressed(i===gram())} onClick={()=>setGram(i)}>{n}-gram</button>)}</div>
                <Facts rows={[["Token 区间",`${pos(token())-gram()-1}–${pos(token())}`],["哈希列",`${8*gram()}–${8*gram()+7}`],["拼接维度","6144"],["Wkv 输出","25600"]]}/>
                <label class="mask"><input type="checkbox" checked={mask()} onChange={e=>setMask(e.currentTarget.checked)}/> 启用当前 Token 的门控注入</label>
              </>}
              {part()==="mhc" && <>
                <h4>输出流</h4>
                <div class="options">{tracks.map(i=><button aria-pressed={pressed(i===stream())} onClick={()=>setStream(i)}>y{i}</button>)}</div>
                <Facts rows={[["子层",roles(step())],["读出 pre 来源",step()<4?"L13 FFN":"L14 Attention"],["comb 矩阵列",String(stream())],["Sinkhorn","20 次"]]}/>
                <p>高亮列对应写回的输出流。C 表示混合矩阵，z 为子层输出。</p>
              </>}
              {part()==="csa" && <>
                <h4>Query {pos(token())} · 读取范围</h4>
                <div class="options">{["本地窗口","压缩历史"].map((text,i)=><button aria-pressed={pressed(i===kind())} onClick={()=>setKind(i)}>{text}</button>)}</div>
                <Positions sample={token()} history={kind()===1}/>
                <p>{kind()===0?"当前 Token 及之前的 127 个位置。":"每两个位置生成一个压缩槽，最多选取 512 个。亮格仅示意分布。"}</p>
                <Facts rows={[["KV 来源","本层"],["Top-K 来源","本层"],["复用结果","L15–19"]]}/>
              </>}
              {part()==="moe" && <>
                <h4>Token {pos(token())} · 路由示意</h4>
                <div class="options route">{demoExperts[token()].map(i=><button aria-pressed={pressed(i===expert())} onClick={()=>setExpert(i)}>{i}</button>)}</div>
                <Facts rows={[["当前专家",expert()===384?"Shared":`#${expert()}`],["路由状态",expert()===384?"始终参与":wanted()?"示例选中":"示例未选"],["激活函数","SwiGLU"],["路由缩放","1.5"]]}/>
                <p>橙色表示示例选中，独立方格为共享专家。</p>
              </>}
              <code>{formula()}</code>
            </>}
          </div>
          <a class="source" href={evidence()} target="_blank" rel="noreferrer">{tab()===2?"vLLM Ascend":"inference/model.py"}<Icon name="link"/></a>
        </aside>
      </div>
      <footer><span>示意数据 · 哈希、注意力命中和专家路由未经推理测量</span><span>Layer 14　/　DeepSeek-V4.1-Flash</span></footer>
    </main>
  </div>
}
