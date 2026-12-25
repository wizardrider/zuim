<?php
final class ZuimClient {
    private string $base;
    public function __construct(private string $token, string $base='http://127.0.0.1:8765', private int $timeout=10) {
        $p=parse_url($base);
        if (!$p || isset($p['user']) || isset($p['pass']) || isset($p['query']) || isset($p['fragment']) || !in_array($p['path']??'', ['', '/'], true) || !isset($p['host']) || !(($p['scheme']??'')==='https' || (($p['scheme']??'')==='http' && in_array($p['host'],['127.0.0.1','localhost','[::1]'],true)))) throw new InvalidArgumentException('Require HTTPS or loopback HTTP');
        if (!preg_match('/^[\x21-\x7e]+$/D',$token) || $timeout<=0) throw new InvalidArgumentException('Token and positive timeout required');
        $this->base=rtrim($base,'/');
    }
    public function request(string $route, ?array $payload=null): array {
        if (!in_array($route,['embed','classify','rank','select-tool','extract','generate','analyze'],true) && !($payload===null && in_array($route,['health','capabilities'],true))) throw new InvalidArgumentException('Unknown route');
        $options=['method'=>$payload===null?'GET':'POST','header'=>"Authorization: Bearer {$this->token}\r\nContent-Type: application/json\r\n",'timeout'=>$this->timeout,'ignore_errors'=>true,'follow_location'=>0];
        if ($payload!==null) $options['content']=json_encode($payload,JSON_THROW_ON_ERROR);
        $raw=@file_get_contents($this->base.'/v1/'.$route,false,stream_context_create(['http'=>$options]));
        if ($raw===false) throw new RuntimeException('Transport error');
        preg_match('/^HTTP\/\S+ (\d{3})/', $http_response_header[0]??'', $m);
        $status=(int)($m[1]??0);
        $data=json_decode($raw,true,512,JSON_THROW_ON_ERROR);
        if ($status<200 || $status>=300) throw new RuntimeException($data['error']['code']??'http_error',$status);
        return $data;
    }
    public function health(): array {return $this->request('health');}
    public function capabilities(): array {return $this->request('capabilities');}
    public function embed(array $texts): array {return $this->request('embed',compact('texts'));}
    public function classify(string $text,array $labels): array {return $this->request('classify',compact('text','labels'));}
    public function rank(string $query,array $documents): array {return $this->request('rank',compact('query','documents'));}
    public function selectTool(string $instruction,array $tools): array {return $this->request('select-tool',compact('instruction','tools'));}
    public function extract(string $text,array $fields): array {return $this->request('extract',compact('text','fields'));}
    public function generate(string $prompt,int $max_new_tokens=64): array {return $this->request('generate',compact('prompt','max_new_tokens'));}
    public function analyze(string $text): array {return $this->request('analyze',compact('text'));}
}
