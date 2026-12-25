export interface Capabilities {api_version:string;service_version:string;model_status:string;operations:string[];production_ready:boolean;}
export interface Result {result:unknown;}
export type Operation='embed'|'classify'|'rank'|'select-tool'|'extract'|'generate'|'analyze';
export class ZuimClient {
 constructor(options:{token:string;baseUrl?:string;timeoutMs?:number});
 health():Promise<{status:string;service_version:string}>;
 capabilities():Promise<Capabilities>;
 request(route:Operation,payload:Record<string,unknown>):Promise<Result>;
 embed(texts:string[]):Promise<Result>;
 classify(text:string,labels:string[]):Promise<Result>;
 rank(query:string,documents:string[]):Promise<Result>;
 selectTool(instruction:string,tools:string[]):Promise<Result>;
 extract(text:string,fields:string[]):Promise<Result>;
 generate(prompt:string,max_new_tokens?:number):Promise<Result>;
 analyze(text:string):Promise<Result>;
}
