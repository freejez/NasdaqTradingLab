#property strict
// Local observation only. No broker connection required by this code.
int OnInit(){
   if(MQLInfoInteger(MQL_TESTER)) return INIT_FAILED;
   if(!EventSetTimer(2)) return INIT_FAILED;
   OnTimer();
   return INIT_SUCCEEDED;
}
void OnDeinit(const int reason){
   EventKillTimer();
   Comment("");
}
void OnTimer(){
   string banner="NasdaqTradingLab | OBSERVATION D.27\n";
   int f=FileOpen("NTL_macro.txt",FILE_READ|FILE_TXT|FILE_ANSI|FILE_COMMON|FILE_SHARE_READ,0,CP_UTF8);
   if(f==INVALID_HANDLE){
      Comment(banner+"Flux indisponible");
      return;
   }
   string version=FileReadString(f);
   string stamp=FileReadString(f);
   string health=FileReadString(f);
   string next=FileReadString(f);
   string alert=FileReadString(f);
   FileClose(f);
   long t=StringToInteger(stamp);
   long age=(long)TimeGMT()-t;
   if(version!="NTL27" || IntegerToString(t)!=stamp || age<0 || age>90 ||
      health=="" || next=="" || alert==""){
      Comment(banner+"Flux invalide ou perime");
      return;
   }
   Comment(banner+health+"\n"+next+"\n"+alert+"\nAge (s) "+IntegerToString(age));
}
