begin;
-- A single private lab per project. Only a database administrator selects its owner.
create table public.od_lab_owner (
 singleton boolean primary key default true check (singleton),
 uid uuid unique not null references auth.users(id) on delete cascade
);
alter table public.od_lab_owner enable row level security;
revoke all on public.od_lab_owner from public, anon, authenticated;
grant select on public.od_lab_owner to authenticated, service_role;
create policy "Owner sees own membership" on public.od_lab_owner for select to authenticated using (uid=(select auth.uid()));

create table public.od_lab_requests (
 id uuid primary key default gen_random_uuid(),
 uid uuid not null default auth.uid() references public.od_lab_owner(uid) on delete cascade,
 created_at timestamptz not null default now(),
 route text not null check (length(route)<=100),
 payload jsonb check (pg_column_size(payload)<8000000),
 state text not null default 'waiting' check(state in ('waiting','running','done','error')),
 response jsonb
);
create index od_queue on public.od_lab_requests(state,created_at);
alter table public.od_lab_requests enable row level security;
revoke all on public.od_lab_requests from public,anon,authenticated;
grant select,insert(route,payload) on public.od_lab_requests to authenticated;
grant select,update,delete on public.od_lab_requests to service_role;
create policy "Read personal results" on public.od_lab_requests for select to authenticated using (uid=(select auth.uid()));
create policy "Owner requests" on public.od_lab_requests for insert to authenticated with check (
 uid=(select auth.uid()) and exists(select 1 from public.od_lab_owner where uid=(select auth.uid()))
);
commit;
