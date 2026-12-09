import json,socket,urllib.request,urllib.parse,time,runpy,sys
original=socket.getaddrinfo
cache={}
def resolve(host,port,*args,**kwargs):
 try: return original(host,port,*args,**kwargs)
 except socket.gaierror:
  if host not in cache or time.time()-cache[host][0]>30:
   url='https://1.1.1.1/dns-query?'+urllib.parse.urlencode({'name':host,'type':'A'})
   req=urllib.request.Request(url,headers={'accept':'application/dns-json'})
   with urllib.request.urlopen(req,timeout=10) as response: answer=json.load(response)
   ips=[x['data'] for x in answer.get('Answer',[]) if x['type']==1]
   if not ips: raise OSError('DNS lookup returned no address')
   cache[host]=(time.time(),ips[0])
  return original(cache[host][1],port,*args,**kwargs)
socket.getaddrinfo=resolve
if __name__=='__main__':
 target=sys.argv[1];sys.argv=sys.argv[1:];runpy.run_path(target,run_name='__main__')
