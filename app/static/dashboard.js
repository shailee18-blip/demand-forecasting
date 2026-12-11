"use strict";

const q = (selector, root = document) => root.querySelector(selector);
const fmt = (value, digits = 0) => value == null ? "—" : Number(value).toLocaleString("en-US", {maximumFractionDigits: digits, minimumFractionDigits: digits});
const date = value => value?.slice(0, 10);
const displayDate = value => new Intl.DateTimeFormat("en-GB", {day:"numeric",month:"short",year:"numeric",timeZone:"UTC"}).format(new Date(date(value)));
const titleCase = word => word[0].toUpperCase() + word.slice(1);
const months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
const state = {page: "", meta: null, data: null, latest: null};
const names = {
  demand: ["Demand overview","Daily forecasts, sales patterns, and where demand is concentrated."],
  drivers: ["Forecast drivers","Measured input importance alongside observed seasonality."],
  models: ["Model performance","Holdout results, rolling validation, and where forecast errors concentrate."],
  inventory: ["Inventory planning","Daily stock recommendations, shortage risk, and the cost of carrying a buffer."],
};
const featureNames = {
  same_weekday_last_year:"Same weekday last year",last_year_nearby_mean:"Prior-year local average",
  annual_level:"Annual demand level",weekday:"Day of week",month:"Month of year",week_of_year:"Week of year",
  annual_sin:"Annual cycle (sine)",annual_cos:"Annual cycle (cosine)",is_weekend:"Weekend flag",
  holiday:"Holiday calendar proxy",lead:"Forecast lead time",store:"Store ID",item:"Item ID",
};
const featureGroups = ["Sales history","Calendar","Product and store","Forecast setup"];
function featureGroup(key) {
  if (["store","item"].includes(key)) return 2;
  if (key === "lead") return 3;
  return /weekday$|^week_of_year$|^is_weekend$|^month$|^holiday$|^annual_(sin|cos)$/.test(key) ? 1 : 0;
}
function featureLabel(key) {
  const match = key.match(/^(lag|mean|std)_(d+)$/);
  return featureNames[key] || (match ? match[2] + "-day " + {lag:"sales lag",mean:"rolling average",std:"sales variability"}[match[1]] : key);
}
function color(index) {
  return getComputedStyle(document.documentElement).getPropertyValue("--s" + (index % 10 + 1)).trim();
}
function token(key) { return getComputedStyle(document.documentElement).getPropertyValue("--" + key).trim(); }
function selected() { return new URLSearchParams({store:q("#store").value,item:q("#item").value}); }
function node(tag,text, className="") {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
}
function panel(id,title,caption,signal, height="",full=false) {
  return '<section class="panel accented'+(full?' full':'')+'" style="--signal:var(--s'+signal+')"><h2>'+title+'</h2><p class="caption">'+caption+'</p><div id="'+id+'" class="chart '+height+'" role="group" aria-label="'+title+' chart"></div></section>';
}
const grid=(left,right,equal=false)=>'<div class="grid'+(equal?' equal':'')+'">'+left+right+'</div>';
function pageContents(page) {
  if (page==="demand") return '<div class="kpis" id="kpis"></div>'+
    grid(panel("outlook","Daily demand outlook","Observed sales and point forecast. Select one pair to see its prediction band.",1),
         panel("ranking","Forecast concentration","Select a store or item bar to filter the dashboard.",2))+
    grid(panel("monthly","Monthly demand vs. last year","Matched dates in the planning horizon.",4,"short"),
         panel("weekly","Forecast by weekday","Average forecast units per day.",3,"short"), true);
  if (page==="drivers") return grid(
    panel("importance","Input importance","Share of total LightGBM split gain across all model inputs.",1,"tall"),
    '<section class="panel accented" style="--signal:var(--s2)"><h2>Input groups</h2><p class="caption">Project-wide split gains by feature family.</p><div id="groups" class="chart short" role="group" aria-label="Feature groups chart"></div><div id="features"></div></section>')+
    grid(panel("weekday-history","Observed weekday seasonality","Daily sales before the holdout.",2,"short"),
         panel("month-history","Observed monthly seasonality","Daily sales before the holdout.",4,"short"),true);
  if (page==="models") return '<div class="kpis" id="kpis"></div>'+
    panel("backtest","Holdout forecast vs. actual sales","Observed and predicted daily units in the selected scope.",1,"",true)+
    grid('<section class="panel accented" style="--signal:var(--s4)"><h2>Model comparison</h2><div class="controls"><label>Evaluation scope<select id="evaluation"><option>Full panel</option><option>Network total</option><option>Three series</option></select></label><label>Error metric<select id="metric"><option>MAE</option><option>RMSE</option><option>MAPE</option><option>sMAPE</option></select></label></div><div id="scores" class="chart" aria-label="Model comparison chart"></div><div id="score-table"></div></section>',
         panel("errors","Where errors concentrate","Store or item MAE by weekday. Select a heatmap cell to inspect its group.",3))+
    panel("folds","Rolling-origin validation","Model and seasonal naive MAE across the three training folds.",2,"short",true);
  return '<div class="kpis" id="kpis"></div>'+
    grid(panel("stock","Demand and stock plan","Recommended units include the daily safety buffer.",1),
         panel("risk","Highest shortage risk","Select a bar to inspect the store-item pair.",3))+
    grid(panel("shortage","Simulated shortage days","Store-item-days with shortages, as a percentage.",3,"short"),
         panel("excess","Simulated leftover stock","Average units per store-item-day.",4,"short"),true)+
    '<section class="panel full accented" style="--signal:var(--s2)"><h2>Daily stock recommendations</h2><p id="plan-caption" class="caption"></p><a id="export" class="download">Download inventory CSV</a><div id="plan"></div></section>';
}
function setKpis(entries) {
  q("#kpis").replaceChildren(...entries.map(([name,value,help],i)=>{
    const card=node("article","","kpi"); card.style.setProperty("--signal",color(i));
    card.append(node("p",name),node("strong",value),node("small",help));
    return card;
  }));
}
const line=(rows,key,name,signal,dash="solid",dateKey="date")=>({
  type:"scatter",mode:"lines",name,x:rows.map(row=>date(row[dateKey])),y:rows.map(row=>row[key]),
  line:{color:color(signal),width:2.25,dash},hovertemplate:"%{y:,.2f}<extra></extra>",
});
function plot(id,traces,options={},onClick=null) {
  const host=q("#"+id);
  const layout={
    autosize:true, paper_bgcolor:"transparent", plot_bgcolor:"transparent", dragmode:false,
    margin:{l:15,r:18,t:24,b:20}, font:{family:"Manrope, sans-serif",color:token("muted"),size:11},
    hoverlabel:{bgcolor:token("hover"),bordercolor:token("edge"),font:{color:token("ink")}},
    legend:{orientation:"h",y:1.03,x:0},
    xaxis:{fixedrange:true,automargin:true,showgrid:false,zeroline:false},
    yaxis:{fixedrange:true,automargin:true,gridcolor:token("edge"),zeroline:false},
    ...options,
  };
  const config={responsive:true,displayModeBar:false,scrollZoom:false,doubleClick:false};
  Plotly.react(host,traces,layout,config).then(()=>{
    host.removeAllListeners("plotly_click");
    if (onClick) host.on("plotly_click",event=>onClick(event.points[0]?.customdata));
  }).catch(()=>{host.textContent="This chart could not render.";});
}
const bars=(labels, values, colors, horizontal=false, customdata=[])=>({
  type:"bar", orientation:horizontal?"h":"v", x:horizontal?values:labels, y:horizontal?labels:values,
  marker:{color:colors},customdata,name:"",hovertemplate:horizontal?"%{y} · %{x:,.2f}<extra></extra>":"%{x} · %{y:,.2f}<extra></extra>",
});
function renderTable(id,columns,rows) {
  const wrap=node("div","","table-wrap"); wrap.tabIndex=0; wrap.setAttribute("aria-label",id+" table");
  const table=node("table",""); const head=node("thead",""); const keys=node("tr","");
  columns.forEach(label=>{const th=node("th",label);th.scope="col";keys.append(th);});
  head.append(keys); table.append(head);
  const body=node("tbody","");
  rows.forEach(({cells,signal})=>{
    const tr=node("tr","");tr.dataset.group=signal;tr.style.setProperty("--signal",color(signal));
    cells.forEach((text,index)=>{
      const td=node("td","");
      if(index===0){const label=node("span","","row-label");label.append(node("i",""),document.createTextNode(text));td.append(label);}
      else td.textContent=text;
      tr.append(td);
    });
    body.append(tr);
  });
  table.append(body);wrap.append(table);q("#"+id).replaceChildren(wrap);
}
function changeFilter(key,value) {
  q("#"+key).value=value;
  loadDashboard();
}
function demand(data) {
  const m=data.metrics;
  setKpis([["Forecast demand",fmt(m.total),"Units in the selected scope"],["Year-over-year growth",(m.growth>0?"+":"")+fmt(m.growth,1)+"%","Compared with the same dates last year"],["Holdout MAPE",fmt(m.mape,1)+"%","Across nonzero observed sales"],["Coverage",fmt(m.pairs),"Store-item combinations"]]);
  const series=[];
  if("lower_95" in data.future[0]){
    series.push({...line(data.future,"lower_95","Lower interval",0),line:{width:0},showlegend:false,hoverinfo:"skip"},
      {...line(data.future,"upper_95","95% prediction band",0),line:{width:0},fill:"tonexty",fillcolor:token("band"),hoverinfo:"skip"});
  }
  series.push(line(data.history,"sales","Actual sales",1),line(data.future,"forecast","Model forecast",0,"dash"));
  plot("outlook",series,{hovermode:"x unified",shapes:[{type:"line",xref:"x",yref:"paper",x0:data.period[0],x1:data.period[0],y0:0,y1:1,line:{color:token("muted"),dash:"dot",width:1}}]});
  const rank=data.rank.rows.slice().reverse(), kind=data.rank.kind;
  plot("ranking",[bars(rank.map(row=>kind==="month"?row[kind]:titleCase(kind)+" "+row[kind]),
    rank.map(row=>row.forecast),rank.map((row,i)=>color(kind==="month"?i:row[kind]-1)),true,rank.map(row=>row[kind]))],{},
    kind==="month"?null:value=>changeFilter(kind,value));
  const categories=data.comparison.map(row=>months[row.month-1]);
  plot("monthly",[{...bars(categories,data.comparison.map(row=>row.prior),color(3)),name:"Actual last year"},
                  {...bars(categories,data.comparison.map(row=>row.forecast),color(0)),name:"Forecast"}],{barmode:"group"});
  plot("weekly",[bars(state.meta.week,data.forecast_weekday,state.meta.week.map((_,i)=>color(i)))]);
}
function drivers(data) {
  const entries=Object.entries(state.meta.selection.feature_gains).sort((a,b)=>a[1]-b[1]);
  const sum=entries.reduce((total,[,gain])=>total+gain,0);
  const share=entries.map(([,gain])=>gain/sum*100);
  const colors=entries.map(([key])=>color(featureGroup(key)));
  plot("importance",[bars(entries.map(([key])=>featureLabel(key)),share,colors,true)],{
    xaxis:{fixedrange:true,automargin:true,ticksuffix:"%",showgrid:false},
    yaxis:{fixedrange:true,automargin:true,showgrid:false},
  });
  const groupShares=featureGroups.map((_,group)=>entries.reduce((total,[key],i)=>total+(featureGroup(key)===group?share[i]:0),0));
  const groups=featureGroups.map((label,i)=>({label,gain:groupShares[i],signal:i})).sort((a,b)=>a.gain-b.gain);
  plot("groups",[bars(groups.map(g=>g.label),groups.map(g=>g.gain),groups.map(g=>color(g.signal)),true)]);
  renderTable("features",["Feature","Group","Gain (%)"],entries.map(([key],i)=>({
    cells:[featureLabel(key),featureGroups[featureGroup(key)],fmt(share[i],2)],signal:featureGroup(key),
  })).reverse());
  plot("weekday-history",[bars(state.meta.week,data.weekday,state.meta.week.map((_,i)=>color(i)))]);
  plot("month-history",[bars(months,data.month,months.map((_,i)=>color(Math.floor(i/3))))]);
}
function scoreView() {
  const scope=q("#evaluation").value, metric=q("#metric").value;
  const rows=state.meta.scores.filter(row=>row.scope===scope).sort((a,b)=>a[metric]-b[metric]);
  const modelSignal=model=>model.startsWith("LightGBM")?0:model==="Prophet"?1:model==="SARIMA"?2:model==="Holt-Winters"?3:4;
  const reverse=rows.slice().reverse();
  plot("scores",[bars(reverse.map(row=>row.model),reverse.map(row=>row[metric]),reverse.map(row=>color(modelSignal(row.model))),true)]);
  renderTable("score-table",["Model","MAE","RMSE","MAPE (%)","sMAPE (%)","Fit (s)"],rows.map(row=>({
    cells:[row.model,...["MAE","RMSE","MAPE","sMAPE","training_seconds"].map(key=>fmt(row[key],2))],signal:modelSignal(row.model),
  })));
}
function models(data) {
  const m=data.metrics;
  setKpis([["Holdout MAE",fmt(m.mae,2),"Units per store-item-day"],["MAE improvement",fmt(m.improvement,1)+"%","Against the seasonal naive baseline"],["Forecast bias",fmt(m.bias,2),"Predicted minus actual units"],["Scored observations",fmt(m.observations),"Store-item-days in scope"]]);
  plot("backtest",[line(data.holdout,"actual","Actual sales",1),line(data.holdout,"forecast","Selected forecast",0,"dash"),
    line(data.holdout,"baseline","Seasonal naive",2,"dot")],{hovermode:"x unified"});
  scoreView();
  const kind=data.error_key, ids=[...new Set(data.errors.map(row=>row[kind]))];
  const z=ids.map(id=>state.meta.week.map((_,weekday)=>data.errors.find(row=>row[kind]===id&&row.weekday===weekday)?.absolute_error));
  const scale=[1,3,0,2].flatMap((signal,i)=>[[i/4,color(signal)],[(i+1)/4,color(signal)]]);
  plot("errors",[{type:"heatmap",x:state.meta.week,y:ids.map(id=>titleCase(kind)+" "+id),z,
    customdata:ids.map(id=>state.meta.week.map(()=>id)),colorscale:scale,xgap:3,ygap:3,zmin:0,
    colorbar:{title:"MAE",thickness:9},hovertemplate:"%{y} · %{x}<br>%{z:.2f} units MAE<extra></extra>"}],{},id=>changeFilter(kind,id));
  const selection=state.meta.selection;
  plot("folds",[selection.selected_model,selection.baseline].map((model,i)=>({
    ...line(state.meta.folds.filter(row=>row.model===model),"MAE",model,i===0?0:2,i===0?"solid":"dot","fold_start"),mode:"lines+markers",
  })));
}
function inventory(data) {
  const m=data.metrics;
  setKpis([["Recommended daily stock",fmt(m.stock),"Average total units in scope"],["Daily safety buffer",fmt(m.buffer),"Average units before rounding"],
    ["Simulated shortage days",fmt(m.shortages,2)+"%","Share of held-out store-item-days"],["Service target",fmt(state.meta.impact.service_target_pct)+"%","One-day replenishment assumption"]]);
  plot("stock",[line(data.future,"forecast","Forecast demand",0),line(data.future,"recommended_stock","Recommended stock",1,"dash")],{hovermode:"x unified"});
  const risk=data.risk.slice().reverse();
  plot("risk",[bars(risk.map(row=>"Store "+row.store+" / Item "+row.item),
    risk.map(row=>row.stockout_day_pct),risk.map(row=>color(row.store-1)),true,risk.map(row=>[row.store,row.item]))],{},pair=>{
      if(!pair)return; q("#store").value=pair[0]; q("#item").value=pair[1]; loadDashboard();
    });
  const labels=["Seasonal naive + buffer","Forecast only","Forecast + buffer"];
  const policies=Object.values(state.meta.impact.policies);
  plot("shortage",[bars(labels,policies.map(row=>row.stockout_day_pct),[color(3),color(2),color(1)],true)]);
  plot("excess",[bars(labels,policies.map(row=>row.excess_units_per_day),[color(3),color(2),color(1)],true)]);
  q("#export").href="/inventory.csv?"+selected();
  q("#plan-caption").textContent="Showing up to 90 of "+fmt(m.rows)+" rows. The CSV contains the full selection.";
  renderTable("plan",["Date","Store","Item","Forecast","95% lower","95% upper","Safety buffer","Recommended"],data.plan.map(row=>({
    cells:[date(row.date),row.store,row.item,fmt(row.forecast,1),fmt(row.lower_95,1),fmt(row.upper_95,1),fmt(row.safety_stock,1),fmt(row.recommended_stock)],
    signal:row.store-1,
  })));
}
const views={demand,drivers,models,inventory};
function render() {
  if (!state.data) return;
  const requested=location.hash.slice(1);
  const page=Object.hasOwn(views,requested)?requested:"demand";
  if (state.page!==page) {
    q("#view").querySelectorAll(".js-plotly-plot").forEach(host=>Plotly.purge(host));
    q("#view").innerHTML='<div class="view-enter">'+pageContents(page)+'</div>';
    state.page=page;
    q("#title").textContent=names[page][0];
    q("#description").textContent=names[page][1];
    document.querySelectorAll("nav a").forEach(a=>a.hash==="#"+page?a.setAttribute("aria-current","page"):a.removeAttribute("aria-current"));
    if(page==="models") q(".controls").addEventListener("change",scoreView);
  }
  q("#period").textContent=displayDate(state.data.period[0])+" – "+displayDate(state.data.period[1]);
  views[page](state.data);
}
async function loadDashboard() {
  state.latest?.abort();
  const current=new AbortController();
  state.latest=current;
  q("#view").setAttribute("aria-busy","true");
  try {
    const response=await fetch("/api/dashboard?"+selected(),{signal:current.signal});
    if(!response.ok) throw new Error("The selected forecast data could not be loaded.");
    const payload=await response.json();
    if(current.signal.aborted)return;
    state.data=payload;
    q("#status").textContent="";
    render();
  } catch(error) {
    if(error.name!=="AbortError") q("#status").textContent=error.message;
  } finally {
    if(!current.signal.aborted) q("#view").setAttribute("aria-busy","false");
  }
}
function applyTheme(dark) {
  document.documentElement.dataset.theme=dark?"dark":"light";
  q("#theme").textContent=dark?"Light theme":"Dark theme";
  q("#theme").setAttribute("aria-pressed",String(dark));
  localStorage.setItem("forecast-theme",dark?"dark":"light");
}
q("#theme").addEventListener("click",()=>{
  applyTheme(document.documentElement.dataset.theme!=="dark");render();
});
applyTheme(localStorage.getItem("forecast-theme")==="dark");
window.addEventListener("hashchange",render);
for(const id of ["store","item"])q("#"+id).addEventListener("change",loadDashboard);
(async()=>{
  try{
    const response=await fetch("/api/meta");
    if(!response.ok)throw new Error("Forecast data is unavailable.");
    state.meta=await response.json();
    for(const key of ["store","item"]){
      const select=q("#"+key);
      for(const value of state.meta[key+"s"]){
        const option=node("option",titleCase(key)+" "+value);option.value=value;select.append(option);
      }
      select.disabled=false;
    }
    loadDashboard();
  } catch(error){q("#status").textContent=error.message;q("#view").setAttribute("aria-busy","false");}
})();
