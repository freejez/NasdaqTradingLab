#property strict
// D.30. Observation only. Quote stays on the chart.
input bool DemoTiming=false;
void TraceBridge(string state, long frame, ulong started){
   static ulong previous=0;
   static int samples=0;
   if(!DemoTiming || samples>=300 || AccountInfoInteger(ACCOUNT_TRADE_MODE)!=ACCOUNT_TRADE_MODE_DEMO) return;
   ulong interval=previous==0 ? 0 : started-previous;
   previous=started;
   samples++;
   PrintFormat("NTL30 sample=%d state=%s frame_ms=%I64d interval_us=%I64u read_us=%I64u",
               samples,state,frame,interval,GetMicrosecondCount()-started);
}
int OnInit(){
   if(MQLInfoInteger(MQL_TESTER) || (_Symbol!="NAS100" && _Symbol!="NAS100.r"))
      return INIT_FAILED;
   if(!EventSetTimer(1)) return INIT_FAILED;
   OnTimer();
   return INIT_SUCCEEDED;
}
void OnDeinit(const int reason){
   EventKillTimer();
   Comment("");
}
string SpreadText(){
   MqlTick q;
   if(!TerminalInfoInteger(TERMINAL_CONNECTED) || !SymbolInfoTick(_Symbol,q) ||
      q.bid<=0 || q.ask<q.bid) return "N/D";
   long age=TimeTradeServer()-q.time;
   if(age<0 || age>5) return "N/D";
   return DoubleToString(q.ask-q.bid,_Digits)+" pts indice";
}
void OnTimer(){
   string panel="NASDAQ TRADING LAB    |    D.30    |    OBSERVATION\n"+
                _Symbol+"    Spread : "+SpreadText()+"\n"+
                "Regime : N/D    |    Choc : N/D\n";
   ulong started=GetMicrosecondCount();
   int f=FileOpen("NTL_dashboard.txt",FILE_READ|FILE_TXT|FILE_ANSI|FILE_COMMON|FILE_SHARE_READ,0,CP_UTF8);
   if(f==INVALID_HANDLE){
      TraceBridge("missing",0,started);
      Comment(panel+"Python hors ligne | Risque et calendrier N/D");
      return;
   }
   string a[9];
   bool valid=true;
   for(int i=0;i<9;i++){
      a[i]=FileReadString(f);
      if(a[i]=="") valid=false;
   }
   FileClose(f);
   long now=(long)TimeGMT()*1000;
   long at=StringToInteger(a[1]), stamp=StringToInteger(a[3]), due=StringToInteger(a[5]);
   if(!valid || (a[0]!="NTL29|NAS100.r" && a[0]!="NTL29|NAS100" && a[0]!="NTL29|NONE") || IntegerToString(at)!=a[1] ||
      IntegerToString(stamp)!=a[3] || IntegerToString(due)!=a[5] ||
      at>now+999 || now-at>=10000 || due<0){
      TraceBridge("invalid_or_stale",at,started);
      Comment(panel+"Python invalide ou perime | Risque et calendrier N/D");
      return;
   }
   TraceBridge("connected",at,started);
   string risk="N/D";
   double p=StringToDouble(a[4]);
   bool bound=(a[0]=="NTL29|"+_Symbol);
   if(!bound && a[2]=="ready") a[2]="symbole incompatible";
   if(bound && a[2]=="ready" && stamp>0 && stamp<=at && now-stamp<5000 &&
      p>=0 && p<=100 && DoubleToString(p,2)+"%"==a[4]){
      int bars=(int)MathRound(p/10);
      risk=a[4]+" [";
      for(int i=0;i<10;i++) risk+=(i<bars ? "#" : ".");
      risk+="] age "+IntegerToString((now-stamp)/1000)+" s";
   }
   string eta="";
   if(due>0){
      long seconds=(due-now)/1000;
      eta=seconds>0 ? StringFormat("T-%02d:%02d:%02d ",(int)(seconds/3600),(int)(seconds/60%60),(int)(seconds%60)) : "Echeance atteinte ";
   }
   Comment(panel+"Python OK | "+a[2]+" | Elargissement >=1 pt / 60 s : "+risk+
           "\n"+a[7]+"\n"+eta+a[6]+"\nAlertes : "+a[8]);
}
