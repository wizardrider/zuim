const operations = new Set(['embed','classify','rank','select-tool','extract','generate','analyze']);
export class ZuimClient {
  constructor({token, baseUrl='http://127.0.0.1:8765', timeoutMs=10000}) {
    const url = new URL(baseUrl);
    if (url.username || url.password || url.search || url.hash || url.pathname !== '/' || !(url.protocol === 'https:' || (url.protocol === 'http:' && ['127.0.0.1','localhost','[::1]'].includes(url.hostname)))) throw new Error('Require HTTPS or loopback HTTP');
    if (!token || !Number.isFinite(timeoutMs) || timeoutMs <= 0) throw new Error('Token and positive timeout required');
    this.base = url.origin; this.token = token; this.timeoutMs = timeoutMs;
  }
  async request(route, payload) {
    if (!(operations.has(route) || (payload === undefined && ['health','capabilities'].includes(route)))) throw new Error('Unknown route');
    const response = await fetch(`${this.base}/v1/${route}`, {method: payload === undefined ? 'GET':'POST', headers:{Authorization:`Bearer ${this.token}`,'Content-Type':'application/json'}, body: payload === undefined ? undefined : JSON.stringify(payload), redirect:'error', signal:AbortSignal.timeout(this.timeoutMs)});
    const body = await response.json();
    if (!response.ok) throw Object.assign(new Error(body.error?.code || 'http_error'),{status:response.status});
    return body;
  }
  health(){return this.request('health');}
  capabilities(){return this.request('capabilities');}
  embed(texts){return this.request('embed',{texts});}
  classify(text,labels){return this.request('classify',{text,labels});}
  rank(query,documents){return this.request('rank',{query,documents});}
  selectTool(instruction,tools){return this.request('select-tool',{instruction,tools});}
  extract(text,fields){return this.request('extract',{text,fields});}
  generate(prompt,max_new_tokens=64){return this.request('generate',{prompt,max_new_tokens});}
  analyze(text){return this.request('analyze',{text});}
}
