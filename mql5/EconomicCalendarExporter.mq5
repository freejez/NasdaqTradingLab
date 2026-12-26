#property script_show_inputs
input datetime StartServer=D'2025.12.01 00:00';
input datetime EndServer=D'2026.12.10 00:00';
input string Country="US";
string Num(long v){if(v==LONG_MIN)return "";return DoubleToString((double)v/1000000.0,6);}
void OnStart(){
 int f=FileOpen("economic_mt5.csv",FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON,',',CP_UTF8);
 if(f==INVALID_HANDLE){Print("File error ",GetLastError());return;}
 FileWrite(f,"value_id","event_id","server_time","period","revision","name","code","importance","unit","multiplier","time_mode","actual","forecast","previous","revised_previous","country");
 int total=0,errors=0;
 for(datetime a=StartServer;a<EndServer;){
 datetime b=a+7*86400;if(b>EndServer)b=EndServer;
 MqlCalendarValue values[];ResetLastError();int n=CalendarValueHistory(values,a,b,Country,NULL);
 if(n<0){Print("FAILED ",TimeToString(a)," error ",GetLastError());errors++;}
 else {for(int i=0;i<n;i++){
 MqlCalendarEvent e;if(!CalendarEventById(values[i].event_id,e)){errors++;continue;}
 FileWrite(f,values[i].id,values[i].event_id,TimeToString(values[i].time,TIME_DATE|TIME_SECONDS),TimeToString(values[i].period,TIME_DATE),values[i].revision,e.name,e.event_code,(int)e.importance,(int)e.unit,(int)e.multiplier,(int)e.time_mode,Num(values[i].actual_value),Num(values[i].forecast_value),Num(values[i].prev_value),Num(values[i].revised_prev_value),Country);total++;
 }Print(TimeToString(a)," rows=",n);}
 FileFlush(f);a=b;
 }
 FileClose(f);Print("Export rows=",total," errors=",errors," path=",TerminalInfoString(TERMINAL_COMMONDATA_PATH),"\\Files\\economic_mt5.csv");
}
