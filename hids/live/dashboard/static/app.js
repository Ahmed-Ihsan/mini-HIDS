/* The miniHids console. Everything that came from a container (names, paths, command lines,
   rule text) reaches the page as a text node, never as markup. */
"use strict";

const T = {
 ar:{ overview:"مركز العمليات", alerts:"التنبيهات", boxes:"الحاويات", sensors:"المستشعرات", settings:"الإعدادات",
  running:"المراقبة تعمل", partly:"المراقبة متعطلة جزئياً", stopped:"المراقبة متوقفة", range:{1:"ساعة",24:"24 ساعة",168:"7 أيام"},
  threat:"مستوى التهديد", lvl:["هادئ","متوسط","مرتفع"], unknown:"مجهول", because:(c,n)=>`${c} هجوم معروف و${n} سلوك جديد دون قرار`,
  kWatched:"حاويات تحت المراقبة", kRate:"معدل التنبيهات", kSensors:"مستشعرات سليمة", perH:"في الساعة", target:"الهدف أقل من 1", notYet:"لم يُقَس بعد", rateNote:"يحتاج ساعة مراقبة بعد الاعتماد", of:"من", reviewN:n=>`${n} تنتظر المراجعة`,
  timeline:"ما خرج عن المعتاد", timelineSub:"سطر لكل حاوية. اضغط على العلامة لمعرفة التفاصيل.", tNew:"سلوك جديد", tCrit:"هجوم معروف", tClosed:"تمت معالجته (باهت)", now:"الآن", ago:x=>`قبل ${x}`, units:["د","س","يوم"],
  asTable:"عرض كجدول", asChart:"عرض كخط زمني", latest:"أحدث التنبيهات المفتوحة", all:"الكل", attention:"تحتاج قرارك", nothing:"لا شيء ينتظرك.", review:"أنهت التعلم وتنتظر مراجعتك", left:x=>`تتعلم، باقي ${x} ساعة`, reviewBtn:"راجع", approveAll:"اعتمد الكل", sureAll:"اضغط ثانية لاعتماد كل ما تعلمته",
  map:"خريطة الخادم", mapSub:"الحاويات داخل المحيط، وما يخرج منه اتصال بالإنترنت", ext:"الإنترنت", mOk:"معتاد", more:n=>`و${n} وجهات أخرى`, feed:"سجل التنبيهات المباشر", host:"الخادم",
  sev:"النوع", box:"الحاوية", what:"ما حدث", count:"التكرار", last:"آخر مرة", status:"الحالة", open:"مفتوح", normal:"طبيعي", dangerous:"خطر",
  search:"ابحث في العمليات والمسارات والعناوين", allBoxes:"كل الحاويات", allTypes:"كل الأنواع", allStatus:"كل الحالات", none:"لا توجد تنبيهات.", noMatch:"لا توجد تنبيهات تطابق التصفية.", shown:(a,b)=>`تُعرض أحدث ${a} من ${b}`,
  markN:"طبيعي", markD:"خطر", selected:n=>`محدد: ${n}`, keys:"للتنقل",
  did:{exec:"شغّلت برنامجاً لأول مرة",connect:"اتصلت بعنوان جديد",write:"كتبت في مجلد جديد",listen:"فتحت منفذاً جديداً",many:"سلوكيات جديدة كثيرة"},
  chain:"سلسلة العمليات", parentL:"العملية الأم", binL:"البرنامج", targetL:{connect:"العنوان",write:"المجلد",listen:"المنفذ"}, started:"شغّلت", did2:{connect:"اتصلت بـ",write:"كتبت في",listen:"استمعت على"}, runtime:"(من خارج الحاوية: docker exec أو المشغّل)",
  details:"التفاصيل", source:"المصدر", srcP:"ملف السلوك", srcF:"قواعد Falco", first:"أول مرة", cmd:"ما سُجل (الأسرار محجوبة)", inReview:"ظهر بعد انتهاء التعلم ولم يُعتمد.",
  addUsual:"طبيعي، أضفه للمعتاد", closeIt:"طبيعي، أغلقه", danger:"خطر، احتفظ به", noblock:"miniHids لا يوقف شيئاً. يسجل قرارك فقط.", saved:n=>`سُجل القرار على ${n} تنبيه`, close:"إغلاق", done:"تم",
  image:"الصورة", state:"الحالة", behaviours:"السلوك المتعلم", openA:"تنبيهات", watching:"مراقَبة", reviewS:"تنتظر المراجعة", learnS:"تتعلم",
  kind:{exec:"تشغيل",connect:"اتصال",listen:"استماع",write:"كتابة"},
  curve:"متى استقر التعلم", curveSub:h=>`عدد السلوكيات المعروفة خلال آخر ${h} من التسجيل. إن استمر الخط بالصعود فالتعلم لم يكتمل.`, settled:"استقر: لم يظهر جديد منذ مدة", rising:"ما زال يزداد", early:"مبكر للحكم", noCurve:"لا يوجد سجل زمني بعد. يظهر الرسم عندما تتعلم الأداة سلوكاً جديداً.",
  learnedList:"ما تعلمته الأداة", approve:"اعتمد هذه الحاوية", sure:"اضغط ثانية للتأكيد", remove:"احذف", removed:"حُذف من المعتاد", back:"كل الحاويات", pending:"ظهر بعد انتهاء التعلم، ولن يُعتمد", find:"ابحث في ما تعلمته", noKeys:"لا شيء يطابق.", noBoxes:"لم تُرصد أي حاوية بعد.",
  sName:"المستشعر", sRole:"مهمته", ok:"سليم", down:"متعطل", roles:["يكتشف الهجمات المعروفة","يرصد التشغيل والاتصال والكتابة","يخبر باسم الحاوية فقط","يتعلم ويقارن وينبه"],
  problems:"المشاكل الحالية", noProblems:"لا مشاكل.", counters:"عدادات الفقد", cn:{unparsed:"أسطر لم تُفهم",unresolved:"أحداث بلا اسم حاوية",notifications_dropped:"إشعارات لم تُرسل"},
  setL:"مدة التعلم", hoursV:n=>`${n} ساعة`, setO:"غير مراقبة (مكونات الأداة نفسها)", setHow:"تُغيَّر الإعدادات في ملف deploy/.env ثم يعاد التشغيل. اللوحة تعرضها فقط.",
  openHidden:n=>`${n} تنبيهاً مفتوحاً لا تتسع لها الصفحة. عالج المعروض أو استعمل minihids alerts.`, cut:(a,b)=>`تُعرض ${a} من ${b}. ابحث لتضييق القائمة.`,
  noKey:"تحتاج هذه الصفحة إلى مفتاح. شغّل الأمر التالي وافتح الرابط الذي يطبعه:", offline:"اللوحة لا تصل إلى الخادم. ما تراه قديم.", loading:"يُحمَّل…",
  staleBanner:"المراقب لا يعمل. لا شيء يُرصد الآن.", toSensors:"افتح المستشعرات" },
 en:{ overview:"Operations", alerts:"Alerts", boxes:"Containers", sensors:"Sensors", settings:"Settings",
  running:"Watching", partly:"Partly blind", stopped:"Not watching", range:{1:"1 h",24:"24 h",168:"7 d"},
  threat:"Threat level", lvl:["Calm","Raised","High"], unknown:"Unknown", because:(c,n)=>`${c} known attacks and ${n} new behaviours undecided`,
  kWatched:"Containers watched", kRate:"Alert rate", kSensors:"Sensors healthy", perH:"per hour", target:"Target: under 1", notYet:"Not measured yet", rateNote:"Needs an hour of watching after approval", of:"of", reviewN:n=>`${n} waiting for review`,
  timeline:"Outside the usual", timelineSub:"One lane per container. Select a mark for details.", tNew:"New behaviour", tCrit:"Known attack", tClosed:"Handled (faded)", now:"now", ago:x=>`${x} ago`, units:["min","h","d"],
  asTable:"Show as table", asChart:"Show as timeline", latest:"Latest open alerts", all:"All", attention:"Needs your decision", nothing:"Nothing is waiting for you.", review:"Finished learning, waiting for review", left:x=>`Learning, ${x} h left`, reviewBtn:"Review", approveAll:"Approve all", sureAll:"Select again to approve everything learned",
  map:"Host map", mapSub:"Containers inside the perimeter; anything leaving it goes to the internet", ext:"internet", mOk:"Usual", more:n=>`and ${n} more destinations`, feed:"Live alert log", host:"host",
  sev:"Type", box:"Container", what:"What happened", count:"Count", last:"Last seen", status:"Status", open:"Open", normal:"Normal", dangerous:"Dangerous",
  search:"Search programs, paths, addresses", allBoxes:"All containers", allTypes:"All types", allStatus:"All statuses", none:"No alerts.", noMatch:"No alerts match these filters.", shown:(a,b)=>`Showing the newest ${a} of ${b}`,
  markN:"Normal", markD:"Dangerous", selected:n=>`${n} selected`, keys:"to move",
  did:{exec:"Ran a program for the first time",connect:"Connected somewhere new",write:"Wrote in a new folder",listen:"Opened a new port",many:"Many new behaviours"},
  chain:"Process chain", parentL:"Parent", binL:"Program", targetL:{connect:"Address",write:"Folder",listen:"Port"}, started:"started", did2:{connect:"connected to",write:"wrote in",listen:"listened on"}, runtime:"(from outside the container: docker exec or the runtime)",
  details:"Details", source:"Source", srcP:"Behaviour profile", srcF:"Falco rules", first:"First seen", cmd:"What was recorded (secrets masked)", inReview:"Seen after learning ended and not approved.",
  addUsual:"Normal, add to usual", closeIt:"Normal, close it", danger:"Dangerous, keep it", noblock:"miniHids blocks nothing. It records your decision.", saved:n=>`Recorded for ${n} alert(s)`, close:"Close", done:"Done",
  image:"Image", state:"State", behaviours:"Learned behaviour", openA:"Alerts", watching:"Watching", reviewS:"Awaiting review", learnS:"Learning",
  kind:{exec:"Runs",connect:"Connects",listen:"Listens",write:"Writes"},
  curve:"Has learning settled?", curveSub:h=>`Known behaviours over the last ${h} of records. A line still climbing means it has not learned enough.`, settled:"Settled: nothing new for a while", rising:"Still growing", early:"Too early to say", noCurve:"No timed record yet. The chart appears when something new is learned.",
  learnedList:"What was learned", approve:"Approve this container", sure:"Select again to confirm", remove:"Remove", removed:"Removed from usual", back:"All containers", pending:"Seen after learning ended; will not be approved", find:"Search what was learned", noKeys:"Nothing matches.", noBoxes:"No container has been seen yet.",
  sName:"Sensor", sRole:"Job", ok:"Healthy", down:"Failing", roles:["Catches known attacks","Sees programs, connections and writes","Answers a container's name only","Learns, compares, alerts"],
  problems:"Current problems", noProblems:"No problems.", counters:"Loss counters", cn:{unparsed:"Lines not understood",unresolved:"Events with no container name",notifications_dropped:"Notifications not sent"},
  setL:"Learning period", hoursV:n=>`${n} hours`, setO:"Not profiled (our own parts)", setHow:"Change settings in deploy/.env and restart. This page only shows them.",
  openHidden:n=>`${n} open alerts do not fit on this page. Settle the ones shown, or use minihids alerts.`, cut:(a,b)=>`Showing ${a} of ${b}. Search to narrow the list.`,
  noKey:"This page needs a key. Run this and open the address it prints:", offline:"Cannot reach the server. What you see is old.", loading:"Loading…",
  staleBanner:"The watcher is not running. Nothing is being watched.", toSensors:"Open sensors" },
};

const KINDS = ["exec","connect","listen","write"];
const stored = name => localStorage.getItem(`minihids-${name}`);
const keep = (name, value) => localStorage.setItem(`minihids-${name}`, value);
const S = {lang:stored("lang") || "ar", dark:stored("theme") !== "light", page:"overview", range:24, open:null, box:null,
  sel:new Set(), q:"", keyq:"", fBox:"", fType:"", fStatus:"open", table:false, toast:"", confirm:null, locked:false, offline:false};
let t = T[S.lang] || T.en, D = null, detail = null, A = [], seen = "", drawnAt = 0, toastTimer;

// The key arrives after "#", which browsers do not send to the server or put in logs.
function takeKey() {
  const found = /[#&]key=([A-Za-z0-9_-]+)/.exec(location.hash);
  if (found) { keep("key", found[1]); history.replaceState(null, "", location.pathname); }
  return Boolean(found);
}
takeKey();

/* ---- server ---- */
async function api(path, body) {
  const headers = {Authorization:`Bearer ${stored("key") || ""}`};
  if (body) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {method:body ? "POST" : "GET", headers, body:body && JSON.stringify(body)});
  if (response.status === 401) { S.locked = true; throw new Error("401"); }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || String(response.status));
  return data;
}

async function refresh(force) {
  let changed = force;
  try {
    const next = await api("/api/state");
    const box = S.box;
    const more = box ? await api(`/api/container?name=${encodeURIComponent(box)}`).catch(() => null) : null;
    const now = Date.parse(next.now);
    const fingerprint = JSON.stringify([{...next, now:0, last_seen:0}, more && {...more, curve_from:0}]);
    changed ||= fingerprint !== seen || S.offline || S.locked || now - drawnAt > 60000;
    seen = fingerprint; D = next; detail = more; S.offline = false; S.locked = false;
    A = D.alerts.map(a => fromServer(a, now));
  } catch {
    changed ||= !S.offline;
    S.offline = true;
  }
  if (changed && document.activeElement?.tagName !== "SELECT") render();
}

async function act(path, body, message) {
  try {
    const result = await api(path, body);
    toast(message(result));
  } catch (e) { toast(e.message); }
  S.sel = new Set(); S.confirm = null;
  await refresh(true);
}
const mark = (ids, status) => { S.open = null; return act("/api/mark", {ids, status}, r => t.saved(r.marked)); };

function toast(text) {
  S.toast = text;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => set({toast:""}), 3000);
}

function fromServer(a, now) {
  const p = a.parts || [];
  const known = {
    exec:{bin:p[0], parent:p[1], target:null},
    connect:{bin:p[0], target:`${p[1]} :${p[2]}`},
    listen:{bin:p[0], target:`${p[1]} :${p[2]}`},
    write:{bin:p[0], target:p[1]},
  }[a.kind] || {bin:null, target:null};
  return {id:a.id, t:a.source === "falco" ? "crit" : "new", box:a.name, kind:a.kind, parts:p, external:a.external, status:a.status,
    n:a.count, reason:a.reason, ev:a.evidence, h:Math.max(0, (now - Date.parse(a.last_seen)) / 3600e3),
    first:Math.max(0, (now - Date.parse(a.first_seen)) / 3600e3), seenAt:Date.parse(a.last_seen), ...known};
}

/* ---- building blocks ---- */
const SVG = new Set(["svg","g","path","line","text","circle","ellipse"]);
function h(tag, props = {}, ...kids) {
  const node = SVG.has(tag) ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "style") node.style.cssText = v;  // the page's policy forbids style attributes
    else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...kids.flat(Infinity).filter(x => x !== null && x !== false && x !== undefined));
  return node;
}
const set = changes => { Object.assign(S, changes); render(); };
const code = x => h("code", {}, x);
const span = hours => {
  const [value, unit] = hours < 1 ? [Math.max(1, Math.round(hours * 60)), t.units[0]] : hours < 48 ? [Math.round(hours), t.units[1]] : [Math.round(hours / 24), t.units[2]];
  return `${value} ${unit}`;
};
const ago = hours => t.ago(span(hours));
const title = a => a.t === "crit" ? a.reason : t.did[a.kind] || t.did.many;
const subject = a => a.target || a.bin || (a.t === "crit" ? a.ev : a.reason);
const short = (name, max = 16) => name.length > max ? `${name.slice(0, max - 1)}…` : name;
const openAlerts = () => A.filter(a => a.status === "open");
const names = () => [...new Set([...D.containers.map(c => c.name), ...A.map(a => a.box)])];
const badge = a => h("span", {class:`badge ${a.t}`}, h("span", {class:`shape ${a.t}`}), a.t === "new" ? t.tNew : t.tCrit);
const statusBadge = s => h("span", {class:"badge" + (s === "dangerous" ? " crit" : s === "normal" ? " good" : "")}, t[s]);
const panel = (head, ...body) => h("section", {class:"panel"}, h("header", {}, ...head), ...body);
const openBox = name => () => { detail = null; set({page:"boxes", box:name, open:null, keyq:"", confirm:null}); refresh(true); };
const onEnter = fn => e => { if (e.key === "Enter") fn(); };

function twoStep(id, label, sure, run, cls = "primary") {
  const armed = S.confirm === id;
  return h("button", {class:`btn ${armed ? "confirm" : cls}`, onclick:() => armed ? run() : set({confirm:id})}, armed ? sure : label);
}

function tip(node, text) {
  const show = () => {
    document.querySelector(".tip")?.remove();
    const box = node.getBoundingClientRect(), bubble = h("div", {class:"tip"}, text);
    document.body.append(bubble);
    bubble.style.top = `${Math.max(8, box.top - bubble.offsetHeight - 6)}px`;
    bubble.style.left = `${Math.min(Math.max(8, box.left - bubble.offsetWidth / 2), innerWidth - bubble.offsetWidth - 8)}px`;
  };
  const hide = () => document.querySelector(".tip")?.remove();
  node.addEventListener("pointerenter", show); node.addEventListener("focus", show);
  node.addEventListener("pointerleave", hide); node.addEventListener("blur", hide);
  return node;
}

function alertTable(list, {select = false, empty = t.none} = {}) {
  if (!list.length) return h("div", {class:"empty"}, empty);
  return h("div", {class:"table-wrap"}, h("table", {},
    h("thead", {}, h("tr", {}, select ? h("th", {}) : null, ...[t.sev, t.box, t.what, t.count, t.last, t.status].map(x => h("th", {}, x)))),
    h("tbody", {}, list.map(a => h("tr", {class:"click" + (S.open === a.id ? " sel" : ""), tabindex:0, onclick:() => set({open:a.id}), onkeydown:onEnter(() => set({open:a.id}))},
      select ? h("td", {class:"tight", onclick:e => e.stopPropagation()}, h("input", {type:"checkbox", "aria-label":`#${a.id}`, checked:S.sel.has(a.id),
        onchange:e => { const sel = new Set(S.sel); e.target.checked ? sel.add(a.id) : sel.delete(a.id); set({sel}); }})) : null,
      h("td", {class:"tight"}, badge(a)),
      h("td", {class:"tight"}, code(a.box)),
      h("td", {}, h("div", {}, h("bdi", {}, title(a))), h("div", {class:"sub"}, code(short(subject(a) || "", 90)))),
      h("td", {class:"tight"}, `×${a.n}`),
      h("td", {class:"tight"}, ago(a.h)),
      h("td", {class:"tight"}, statusBadge(a.status)))))));
}

/* ---- overview ---- */
const crowd = (lane, i, span) => lane.slice(0, i).filter(a => (lane[i].h - a.h) / span < .02).length;

function timeline() {
  const span = S.range, inRange = A.filter(a => a.h <= span);
  const head = [h("h2", {}, t.timeline), h("div", {class:"legend"},
      h("span", {}, h("span", {class:"shape new"}), t.tNew), h("span", {}, h("span", {class:"shape crit"}), t.tCrit), h("span", {class:"sub"}, t.tClosed)),
    h("button", {class:"btn", onclick:() => set({table:!S.table})}, S.table ? t.asChart : t.asTable)];
  if (S.table) return panel(head, alertTable(inRange));
  const ticks = [4, 3, 2, 1].map(i => span / 4 * i).map(x => span === 1 ? `-${x * 60}m` : span === 24 ? `-${x}h` : `-${x / 24}d`);
  const learning = new Set(D.containers.filter(c => c.state === "learning").map(c => c.name));
  return panel(head, h("div", {class:"lanes"},
    h("p", {class:"sub"}, t.timelineSub),
    names().map(name => h("div", {class:"lane"},
      h("button", {class:"name", title:name, onclick:openBox(name)}, short(name, 18)),
      h("div", {class:"track" + (learning.has(name) ? " learn" : "")},
        inRange.filter(a => a.box === name).sort((x, y) => x.h - y.h).map((a, i, lane) => tip(h("button", {class:"mark" + (a.status !== "open" ? " closed" : ""),
          style:`left:${100 - a.h / span * 97 - 1.5}%;margin-left:${-11 - 15 * Math.min(crowd(lane, i, span), 6)}px`, "aria-label":`${a.box}: ${title(a)}`, onclick:() => set({open:a.id})},
          h("span", {class:`shape ${a.t}`})), `${title(a)}: ${short(subject(a) || "", 60)} (${ago(a.h)})`))))),
    h("div", {class:"axis"}, h("div", {}), h("div", {}, [...ticks, t.now].map(x => h("span", {}, x))))));
}

function sensors() {
  const has = word => D.problems.some(p => p.toLowerCase().includes(word));
  const ours = !D.running || D.problems.some(p => !/falco|tetragon|docker/i.test(p));
  return [["Falco", 0, has("falco")], ["Tetragon", 1, has("tetragon")], ["docker-proxy", 2, has("docker")], ["core", 3, ours]]
    .map(([name, role, bad]) => ({name, role, state:!D.running && role !== 3 ? "unknown" : bad ? "down" : "ok"}));
}

function kpis() {
  const {crit, new:fresh} = D.open;
  const level = crit ? 2 : fresh ? 1 : 0;
  // while partly blind, "calm" and "raised" are not known; a known attack still is
  const blind = level < 2 && (!D.running || S.offline || D.problems.length > 0);
  const threat = h("div", {class:"kpi threat " + (blind ? "unknown" : ["low", "mid", "high"][level])}, h("div", {class:"l"}, t.threat),
    h("div", {class:"v"}, blind ? t.unknown : t.lvl[level]),
    h("div", {class:"levels", "aria-hidden":"true"}, [0, 1, 2].map(i => h("i", {class:!blind && i <= level ? "on" : ""}))),
    h("div", {class:"sub"}, t.because(crit, fresh)));
  const cell = (label, value, note) => h("div", {class:"kpi"}, h("div", {class:"l"}, label), h("div", {class:"v"}, value), h("div", {class:"sub"}, note));
  const watched = D.containers.filter(c => c.state === "watching").length, measured = D.rate && D.rate.hours >= 1;
  const all = sensors(), healthy = all.filter(s => s.state === "ok").length;
  return h("section", {class:"panel kpis"}, threat,
    cell(t.kWatched, [String(watched), h("small", {}, `${t.of} ${D.containers.length}`)], t.reviewN(D.containers.filter(c => c.state === "review").length)),
    measured ? cell(t.kRate, [(D.rate.alerts / D.rate.hours).toFixed(2), h("small", {}, t.perH)], t.target) : cell(t.kRate, h("small", {}, t.notYet), t.rateNote),
    cell(t.kSensors, [String(healthy), h("small", {}, `${t.of} ${all.length}`)], !D.running ? t.stopped : D.problems.length ? t.partly : t.running));
}

function destinations() {
  const calm = D.containers.flatMap(c => c.external.map(d => ({from:c.name, to:`${d.net} :${d.port}`, alert:null})));
  const bad = openAlerts().filter(a => a.kind === "connect" && a.external).map(a => ({from:a.box, to:a.target, alert:a.id}));
  const all = [...bad, ...calm.filter(c => !bad.some(b => b.from === c.from && b.to === c.to))];
  const places = [...new Set(all.map(o => o.to))];  // one dot for a destination, however many call it
  return {shown:all.filter(o => places.indexOf(o.to) < 9), places:places.slice(0, 9), hidden:Math.max(0, places.length - 9)};
}

function hostMap() {
  const cx = 420, cy = 260, open = openAlerts(), list = D.containers;
  const at = Object.fromEntries(list.map((c, i) => { const a = -Math.PI / 2 + i * 2 * Math.PI / list.length; return [c.name, [cx + 255 * Math.cos(a), cy + 185 * Math.sin(a)]]; }));
  const g = (props, ...kids) => h("g", props, ...kids);
  const {shown, places, hidden} = destinations();
  const links = shown.filter(o => at[o.from]).map(o => {
    const bad = o.alert !== null, [x, y] = at[o.from], ox = 815, oy = 70 + places.indexOf(o.to) * 46;
    const color = bad ? "var(--crit)" : "var(--accent)";
    return g({}, h("path", {d:`M${x},${y} Q${(x + ox) / 2 + 40},${(y + oy) / 2 - 26} ${ox},${oy}`, fill:"none", stroke:color,
        "stroke-width":bad ? 2.2 : 1, "stroke-dasharray":bad ? "8 6" : "2 4", class:bad ? "flow" : "", opacity:bad ? 1 : .55}),
      h("circle", {cx:ox, cy:oy, r:5, fill:color}),
      h("text", {x:ox, y:oy + 19, "text-anchor":"middle", class:bad ? "" : "dim", style:bad ? "fill:var(--crit-ink)" : ""}, short(o.to, 24)));
  });
  const nodes = list.map(c => {
    const [x, y] = at[c.name], mine = open.filter(a => a.box === c.name);
    const color = mine.some(a => a.t === "crit") ? "var(--crit)" : mine.length || c.state === "review" ? "var(--new)" : c.state === "learning" ? "var(--ink3)" : "var(--accent)";
    return tip(g({class:"node-hit", tabindex:0, role:"button", "aria-label":`${c.name}: ${mine.length}`, onclick:openBox(c.name), onkeydown:onEnter(openBox(c.name))},
      mine.length ? h("circle", {cx:x, cy:y, r:15, fill:"none", stroke:color, "stroke-width":2, class:"ping"}) : null,
      h("circle", {class:"body", cx:x, cy:y, r:15, fill:"var(--panel)", stroke:color, "stroke-width":2, "stroke-dasharray":c.state === "learning" ? "3 3" : "none"}),
      h("path", {d:`M${x},${y - 7}l6,3.5v7l-6,3.5l-6,-3.5v-7z`, fill:"none", stroke:color, "stroke-width":1.4}),
      h("text", {x, y:y + (y < cy - 20 ? -23 : 31), "text-anchor":"middle"}, short(c.name))),
      `${c.name}  |  ${mine.length} ${t.openA}`);
  });
  const spokes = list.map(c => h("line", {x1:cx, y1:cy, x2:at[c.name][0], y2:at[c.name][1], stroke:"var(--line)"}));
  const turn = `animation-delay:${-(Date.now() / 1000 % 9)}s`;  // a redraw must not restart the sweep
  const svg = h("svg", {class:"map", viewBox:"0 0 900 500"},
    [70, 135].map(r => h("ellipse", {cx, cy, rx:r * 1.38, ry:r, fill:"none", stroke:"var(--line)"})),
    h("ellipse", {cx, cy, rx:325, ry:232, fill:"none", stroke:"var(--accent)", "stroke-dasharray":"10 7", opacity:.45}),
    g({class:"sweep", "aria-hidden":"true", style:turn}, h("path", {d:`M${cx},${cy}L${cx},${cy - 180}A180,180 0 0 1 ${cx + 127},${cy - 127}z`, fill:"var(--accent)", opacity:.09}),
      h("line", {x1:cx, y1:cy, x2:cx, y2:cy - 180, stroke:"var(--accent)", opacity:.5})),
    spokes, links,
    h("path", {d:`M${cx},${cy - 26}l23,9v15c0,14-10,23-23,29c-13-6-23-15-23-29v-15z`, fill:"var(--sunk)", stroke:"var(--accent)", "stroke-width":2}),
    h("text", {x:cx, y:cy + 6, "text-anchor":"middle"}, t.host),
    shown.length ? h("text", {x:815, y:34, "text-anchor":"middle", class:"dim"}, t.ext) : null,
    hidden ? h("text", {x:815, y:492, "text-anchor":"middle", class:"dim"}, t.more(hidden)) : null,
    nodes);
  return panel([h("h2", {}, t.map), h("div", {class:"legend"}, h("span", {}, h("span", {class:"sw", style:"background:var(--accent)"}), t.mOk),
      h("span", {}, h("span", {class:"shape new"}), t.tNew), h("span", {}, h("span", {class:"shape crit"}), t.tCrit))],
    h("div", {style:"padding:8px 12px 12px"}, h("p", {class:"sub", style:"margin:0"}, t.mapSub), svg));
}

function feed() {
  const list = A.filter(a => a.h <= S.range).slice(0, 80);
  return panel([h("h2", {}, t.feed), h("span", {class:"pulse" + (D.running && !D.problems.length ? "" : " bad")})],
    list.length ? h("ul", {class:"feed"}, list.map(a => h("li", {class:a.t}, h("button", {onclick:() => set({open:a.id})},
      h("time", {}, new Date(a.seenAt).toTimeString().slice(0, 8)), h("b", {class:"lvl"}, a.t === "crit" ? "CRIT" : "NEW"),
      h("span", {class:"msg"}, short(`${a.box}  ${a.bin || ""}${a.target ? " → " + a.target : ""}`, 90), h("span", {}, h("bdi", {}, title(a)))))))) : h("div", {class:"empty"}, t.none));
}

function overview() {
  if (!D.containers.length && !A.length) return [kpis(), h("section", {class:"panel note"}, t.noBoxes)];
  const waiting = D.containers.filter(c => c.state !== "watching");
  const reviews = waiting.filter(c => c.state === "review").length;
  return [kpis(), h("div", {class:"scope"}, hostMap(), feed()), timeline(), h("div", {class:"two"},
    panel([h("h2", {}, t.latest), h("button", {class:"btn", onclick:() => set({page:"alerts"})}, t.all)], alertTable(openAlerts().slice(0, 6))),
    panel([h("h2", {}, t.attention), reviews > 1 ? twoStep("all", t.approveAll, t.sureAll, () => act("/api/approve", {all:true}, () => t.done)) : null],
      waiting.length ? h("table", {}, h("tbody", {}, waiting.map(c => h("tr", {},
        h("td", {}, code(c.name), h("div", {class:"sub"}, c.state === "review" ? t.review : t.left(c.hours_left))),
        h("td", {class:"tight"}, c.state === "review"
          ? h("button", {class:"btn primary", onclick:openBox(c.name)}, t.reviewBtn)
          : h("div", {class:"meter"}, h("i", {style:`width:${Math.max(0, Math.min(100, (1 - c.hours_left / D.learn_hours) * 100))}%`})))))))
        : h("div", {class:"empty"}, t.nothing)))];
}

/* ---- alerts ---- */
function filtered() {
  const q = S.q.toLowerCase();
  return A.filter(a => (!S.fBox || a.box === S.fBox) && (!S.fType || a.t === S.fType) && (!S.fStatus || a.status === S.fStatus)
    && (!q || [a.box, a.bin, a.parent, a.target, a.ev, a.reason].join(" ").toLowerCase().includes(q)));
}

function select(value, key, options) {
  return h("select", {"aria-label":options[0][1], onchange:e => { e.target.blur(); set({[key]:e.target.value, sel:new Set()}); }},
    options.map(([v, label]) => h("option", {value:v, selected:v === value}, label)));
}

function alertsPage() {
  const list = filtered(), ids = list.filter(a => S.sel.has(a.id)).map(a => a.id);
  return [panel([h("div", {class:"filters"},
      h("input", {type:"search", id:"q", value:S.q, placeholder:t.search, "aria-label":t.search, oninput:e => set({q:e.target.value})}),
      select(S.fBox, "fBox", [["", t.allBoxes], ...names().map(n => [n, n])]),
      select(S.fType, "fType", [["", t.allTypes], ["new", t.tNew], ["crit", t.tCrit]]),
      select(S.fStatus, "fStatus", [["", t.allStatus], ["open", t.open], ["normal", t.normal], ["dangerous", t.dangerous]])),
    h("span", {class:"sub", style:"margin-inline-start:auto"}, ids.length ? t.selected(ids.length) : ""),
    h("button", {class:"btn", disabled:!ids.length, onclick:() => mark(ids, "normal")}, t.markN),
    h("button", {class:"btn danger", disabled:!ids.length, onclick:() => mark(ids, "dangerous")}, t.markD)],
    alertTable(list, {select:true, empty:A.length ? t.noMatch : t.none})),
    h("div", {class:"sub"}, h("span", {class:"kbd"}, "J"), " ", h("span", {class:"kbd"}, "K"), ` ${t.keys}   `,
      h("span", {class:"kbd"}, "N"), ` ${t.markN}   `, h("span", {class:"kbd"}, "D"), ` ${t.markD}`,
      D.alerts_total > A.length ? `   ${t.shown(A.length, D.alerts_total)}` : "")];
}

/* ---- containers ---- */
const stack = c => tip(h("div", {class:"stack", tabindex:0, role:"img", "aria-label":KINDS.map(k => `${t.kind[k]} ${c.kinds[k]}`).join(", ")},
  KINDS.filter(k => c.kinds[k]).map(k => h("i", {style:`flex:${c.kinds[k]};background:var(--k-${k})`}))), KINDS.map(k => `${t.kind[k]} ${c.kinds[k]}`).join("  |  "));
const kindLegend = () => h("div", {class:"legend"}, KINDS.map(k => h("span", {}, h("span", {class:"sw", style:`background:var(--k-${k})`}), t.kind[k])));
const stateBadge = c => h("span", {class:"badge" + (c.state === "watching" ? " good" : c.state === "review" ? " new" : "")},
  c.state === "watching" ? t.watching : c.state === "review" ? t.reviewS : t.left(c.hours_left));

function boxesPage() {
  const c = D.containers.find(x => x.name === S.box);
  if (c) return boxPage(c);
  if (!D.containers.length) return [h("section", {class:"panel note"}, t.noBoxes)];
  return [panel([h("h2", {}, t.boxes), kindLegend()], h("div", {class:"table-wrap"}, h("table", {},
    h("thead", {}, h("tr", {}, [t.box, t.image, t.state, t.behaviours, "", t.openA].map(x => h("th", {}, x)))),
    h("tbody", {}, D.containers.map(c => h("tr", {class:"click", tabindex:0, onclick:openBox(c.name), onkeydown:onEnter(openBox(c.name))},
      h("td", {class:"tight"}, code(c.name)), h("td", {class:"tight"}, code(`sha256:${c.image}`)),
      h("td", {class:"tight"}, stateBadge(c)), h("td", {}, stack(c)), h("td", {class:"tight"}, String(c.total)),
      h("td", {class:"tight"}, c.open_alerts ? h("span", {class:"badge new"}, String(c.open_alerts)) : h("span", {class:"sub"}, "0"))))))))];
}

function curve() {
  if (!detail.curve) return panel([h("h2", {}, t.curve)], h("div", {class:"empty"}, t.noCurve));
  const data = detail.curve, hours = Math.max(0, (Date.parse(D.now) - Date.parse(detail.curve_from)) / 3600e3);
  const W = 600, H = 160, pad = 34, max = Math.max(10, Math.ceil(Math.max(...data) / 10) * 10), last = data.length - 1;
  const x = i => pad + i * (W - pad - 14) / last, y = v => H - 20 - v / max * (H - 32);
  const at = i => hours * i / last;
  const label = v => v < 2 ? `${Math.round(v * 60)}m` : `${Math.round(v)}h`;
  const svg = h("svg", {class:"curve", viewBox:`0 0 ${W} ${H}`, preserveAspectRatio:"none", role:"img", "aria-label":`${t.curve}: ${data[0]} → ${data[last]}`, style:"direction:ltr"},
    [0, max / 2, max].map(v => [h("line", {x1:pad, x2:W - 10, y1:y(v), y2:y(v), stroke:"var(--line)"}), h("text", {x:0, y:y(v) + 4}, String(v))]),
    h("path", {d:data.map((v, i) => `${i ? "L" : "M"}${x(i)},${y(v)}`).join(""), fill:"none", stroke:"var(--k-exec)", "stroke-width":2, "vector-effect":"non-scaling-stroke"}),
    data.map((v, i) => tip(h("circle", {cx:x(i), cy:y(v), r:6, fill:"transparent", tabindex:0}), `${label(at(i))}: ${v}`)),
    h("circle", {cx:x(last), cy:y(data[last]), r:4, fill:"var(--k-exec)"}),
    [0, 4, 8, last].map(i => h("text", {x:x(i), y:H - 4, "text-anchor":"middle"}, label(at(i)))));
  const verdict = hours < 6 ? ["", t.early] : data[last] - data[last - 3] <= 1 ? ["good", t.settled] : ["new", t.rising];
  return panel([h("h2", {}, t.curve), h("span", {class:`badge ${verdict[0]}`}, verdict[1])],
    h("div", {style:"padding:10px 16px"}, h("p", {class:"sub", style:"margin:0 0 6px"}, t.curveSub(span(hours))), svg));
}

function boxPage(c) {
  const head = h("div", {class:"filters"}, h("button", {class:"btn", onclick:() => { detail = null; set({box:null}); }}, t.back),
    h("h1", {}, h("bdi", {}, c.name)), code(`sha256:${c.image}`), stateBadge(c), h("span", {style:"margin-inline-start:auto"}),
    c.state === "review" ? twoStep(`box:${c.name}`, t.approve, t.sure, () => act("/api/approve", {name:c.name}, () => t.done)) : null);
  if (!detail || detail.name !== c.name) return [head, h("section", {class:"panel note"}, t.loading)];
  const most = Math.max(1, ...KINDS.map(k => c.kinds[k]));
  const q = S.keyq.toLowerCase();
  const keys = detail.keys.filter(k => !q || k.parts.join(" ").toLowerCase().includes(q));
  const shown = [...keys.filter(k => k.pending), ...keys.filter(k => !k.pending)].slice(0, 400);
  return [head, h("div", {class:"two"}, curve(),
      panel([h("h2", {}, t.behaviours), h("span", {class:"sub"}, String(c.total))], h("table", {}, h("tbody", {}, KINDS.map(k => h("tr", {},
        h("td", {class:"tight"}, h("span", {class:"legend"}, h("span", {}, h("span", {class:"sw", style:`background:var(--k-${k})`}), t.kind[k]))),
        h("td", {}, h("div", {class:"meter", style:"width:100%"}, h("i", {style:`width:${c.kinds[k] / most * 100}%;background:var(--k-${k})`}))),
        h("td", {class:"tight"}, String(c.kinds[k])))))))),
    panel([h("h2", {}, t.learnedList), h("div", {class:"filters"}, h("input", {type:"search", id:"keyq", value:S.keyq, placeholder:t.find, "aria-label":t.find, oninput:e => set({keyq:e.target.value})})), kindLegend()],
      keys.length > shown.length ? h("p", {class:"sub", style:"padding:8px 16px;margin:0"}, t.cut(shown.length, keys.length)) : null,
      shown.length ? h("div", {class:"table-wrap"}, h("table", {}, h("tbody", {}, shown.map(k => h("tr", {},
        h("td", {class:"tight"}, h("span", {class:"sw", style:`display:inline-block;background:var(--k-${k.kind});margin-inline-end:8px`}), t.kind[k.kind]),
        h("td", {}, code(k.parts.join("  |  "))),
        h("td", {class:"tight", style:"text-align:end"}, k.pending ? h("span", {class:"badge new"}, t.pending)
          : twoStep(`key:${k.number}`, t.remove, t.sure, () => act("/api/forget", {name:c.name, number:k.number}, () => t.removed), ""))))))) : h("div", {class:"empty"}, t.noKeys))];
}

/* ---- sensors and settings ---- */
function sensorsPage() {
  const counters = Object.keys(t.cn);
  return [panel([h("h2", {}, t.sensors)], h("div", {class:"table-wrap"}, h("table", {},
      h("thead", {}, h("tr", {}, [t.sName, t.sRole, t.status].map(x => h("th", {}, x)))),
      h("tbody", {}, sensors().map(s => h("tr", {}, h("td", {class:"tight"}, code(s.name)), h("td", {}, t.roles[s.role]),
        h("td", {class:"tight"}, h("span", {class:"badge " + (s.state === "ok" ? "good" : s.state === "down" ? "crit" : "")}, s.state === "ok" ? t.ok : s.state === "down" ? t.down : t.unknown)))))))),
    panel([h("h2", {}, t.problems)], D.problems.length ? h("table", {}, h("tbody", {}, D.problems.map(p => h("tr", {}, h("td", {}, h("bdi", {}, p)))))) : h("div", {class:"empty"}, t.noProblems)),
    panel([h("h2", {}, t.counters)], h("div", {class:"kpis", style:"grid-template-columns:repeat(3,minmax(0,1fr))"},
      counters.map(name => h("div", {class:"kpi"}, h("div", {class:"v"}, String(D.counters[name] || 0)), h("div", {class:"sub"}, t.cn[name])))))];
}

function settingsPage() {
  return [panel([h("h2", {}, t.settings)], h("div", {style:"padding:16px"},
    h("dl", {}, h("dt", {}, t.setL), h("dd", {}, t.hoursV(D.learn_hours)), h("dt", {}, t.setO), h("dd", {}, code(D.ignored.join("  ") || "-"))),
    h("p", {class:"sub"}, t.setHow)))];
}

/* ---- one alert ---- */
function drawer() {
  const a = A.find(x => x.id === S.open);
  if (!a) return null;
  const c = D.containers.find(x => x.name === a.box), rule = a.t === "crit";
  const node = (label, value, cls) => h("div", {class:"node" + (cls ? ` ${cls}` : "")}, h("span", {class:"sub"}, label), code(value));
  const parent = a.parent === "<runtime>" ? t.runtime : a.parent;
  const chain = !rule && a.bin ? h("div", {}, h("h2", {style:"margin-bottom:8px"}, t.chain), h("div", {class:"chain"},
    parent ? [node(t.parentL, parent), h("div", {class:"edge"}, t.started)] : null,
    node(t.binL, a.bin, a.target ? null : a.t),
    a.target ? [h("div", {class:"edge"}, t.did2[a.kind]), node(t.targetL[a.kind], a.target, a.t)] : null)) : null;
  const record = a.ev === "seen during review" ? h("p", {}, t.inReview) : h("pre", {}, a.ev);
  const row = (label, value) => [h("dt", {}, label), h("dd", {}, value)];
  return [h("div", {class:"scrim", onclick:() => set({open:null})}),
    h("div", {class:"drawer", role:"dialog", "aria-modal":"true", "aria-label":title(a)},
      h("header", {}, h("div", {}, badge(a), h("h2", {style:"margin-top:6px;font-size:16px"}, h("bdi", {}, title(a))), h("span", {class:"sub"}, code(a.box))),
        h("button", {class:"btn", onclick:() => set({open:null})}, t.close)),
      h("div", {class:"body"},
        chain,
        h("div", {}, h("h2", {style:"margin-bottom:8px"}, t.cmd), record),
        h("div", {}, h("h2", {style:"margin-bottom:8px"}, t.details), h("dl", {},
          row(t.source, rule ? t.srcF : t.srcP), row(t.count, `×${a.n}`), row(t.first, ago(a.first)), row(t.last, ago(a.h)),
          row(t.status, statusBadge(a.status)), c ? row(t.image, code(`sha256:${c.image}`)) : null)),
        !rule && c ? h("div", {}, h("h2", {style:"margin-bottom:8px"}, t.behaviours), h("div", {style:"margin-bottom:8px"}, stack(c)), kindLegend()) : null),
      h("footer", {},
        h("button", {class:"btn primary", onclick:() => mark([a.id], "normal")}, rule || !a.kind ? t.closeIt : t.addUsual),
        h("button", {class:"btn danger", onclick:() => mark([a.id], "dangerous")}, t.danger),
        h("span", {class:"sub"}, t.noblock)))];
}

/* ---- frame ---- */
const PAGES = {overview, alerts:alertsPage, boxes:boxesPage, sensors:sensorsPage, settings:settingsPage};
const ICONS = {overview:"M3 3h8v8H3zM13 3h8v5h-8zM13 10h8v11h-8zM3 13h8v8H3z", alerts:"M12 3a6 6 0 0 0-6 6v5l-2 3h16l-2-3V9a6 6 0 0 0-6-6zM10 20a2 2 0 0 0 4 0",
  boxes:"M12 3l9 5v8l-9 5-9-5V8zM3 8l9 5 9-5M12 13v8", sensors:"M2 12h4l3-8 6 16 3-8h4", settings:"M4 7h10M18 7h2M4 17h2M10 17h10M16 5v4M8 15v4"};
const icon = d => h("svg", {width:17, height:17, viewBox:"0 0 24 24", "aria-hidden":"true"}, h("path", {d, fill:"none", stroke:"currentColor", "stroke-width":1.8, "stroke-linejoin":"round", "stroke-linecap":"round"}));

function render() {
  t = T[S.lang] || T.en;
  const html = document.documentElement;
  html.lang = S.lang; html.dir = S.lang === "ar" ? "rtl" : "ltr"; html.dataset.theme = S.dark ? "dark" : "light";
  const root = document.getElementById("root");
  if (S.locked || !D) {
    root.replaceChildren(h("main", {}, h("section", {class:"panel note"}, S.locked
      ? [h("p", {}, t.noKey), h("pre", {}, "deploy/minihids dashboard-url")] : S.offline ? t.offline : t.loading)));
    return;
  }
  drawnAt = Date.parse(D.now);
  const focused = document.activeElement?.id, caret = document.activeElement?.selectionStart;
  const scrolled = [".feed", ".drawer .body"].map(q => [q, document.querySelector(q)?.scrollTop || 0]);
  document.querySelector(".tip")?.remove();
  const open = D.open.crit + D.open.new, status = !D.running ? t.stopped : D.problems.length ? t.partly : t.running;
  const nav = h("aside", {}, h("div", {class:"logo"}, icon("M12 2l8 3v6c0 5-3.5 9-8 11-4.5-2-8-6-8-11V5z"), "miniHids"),
    h("nav", {}, Object.keys(PAGES).map(p => h("button", {"aria-current":S.page === p ? "page" : false, onclick:() => { detail = null; set({page:p, box:null, open:null, sel:new Set(), confirm:null}); }},
      icon(ICONS[p]), h("span", {}, t[p]), p === "alerts" && open ? h("span", {class:"n"}, String(open)) : null))),
    h("div", {class:"host"}, h("span", {class:"pulse" + (D.running && !D.problems.length ? "" : " bad")}), status));
  const top = h("div", {class:"top"}, h("h1", {}, t[S.page]),
    S.page === "overview" ? h("div", {class:"seg", role:"group"}, [1, 24, 168].map(r => h("button", {"aria-pressed":String(S.range === r), onclick:() => set({range:r})}, t.range[r]))) : null,
    h("button", {class:"btn", onclick:() => { const lang = S.lang === "ar" ? "en" : "ar"; keep("lang", lang); set({lang}); }}, S.lang === "ar" ? "English" : "العربية"),
    h("button", {class:"btn", "aria-label":"theme", onclick:() => { keep("theme", S.dark ? "light" : "dark"); set({dark:!S.dark}); }}, S.dark ? "☀" : "☾"));
  const fault = [S.offline ? t.offline : !D.running ? t.staleBanner : D.problems.join("  |  "),
    D.open_hidden ? t.openHidden(D.open_hidden) : ""].filter(Boolean).join("  |  ");
  const banner = fault ? h("div", {class:"banner", role:"alert"}, h("span", {class:"shape crit"}), h("span", {style:"margin-inline-end:auto"}, h("bdi", {}, fault)),
    h("button", {class:"btn", onclick:() => set({page:"sensors", box:null})}, t.toSensors)) : null;
  root.replaceChildren(...[h("div", {class:"shell"}, nav, h("div", {style:"min-width:0"}, top, h("main", {}, banner, PAGES[S.page]()))),
    drawer(), S.toast ? h("div", {class:"toast", role:"status"}, S.toast) : null].flat(Infinity).filter(Boolean));
  if (focused === "q" || focused === "keyq") { const input = document.getElementById(focused); input?.focus(); input?.setSelectionRange(caret, caret); }
  for (const [q, top_] of scrolled) { const el = document.querySelector(q); if (el) el.scrollTop = top_; }
}

addEventListener("keydown", e => {
  if (!D || e.target.matches("input,select") || e.ctrlKey || e.metaKey) return;
  if (e.key === "Escape") return set({open:null, confirm:null});
  if (S.page !== "alerts") return;
  const list = filtered(), at = list.findIndex(a => a.id === S.open);
  const key = e.code.replace("Key", "");
  if (key === "J" || key === "K") { const next = list[Math.max(0, Math.min(list.length - 1, at + (key === "J" ? 1 : -1)))]; if (next) set({open:next.id}); }
  if (S.open && key === "N") mark([S.open], "normal");
  if (S.open && key === "D") mark([S.open], "dangerous");
});

addEventListener("hashchange", () => { if (takeKey()) refresh(true); });  // the link, in a tab already open
render();
refresh(true);
setInterval(refresh, 5000);
