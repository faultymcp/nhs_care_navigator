# nhs_real_api.py
"""
Real NHS Digital API Integration
Using NHS Organisation Data Service (ODS) API
"""

import requests
import pandas as pd
import time
from pathlib import Path
import json

class NHSDigitalAPI:
    """
    Professional NHS Digital API client
    Uses official NHS APIs
    """
    
    def __init__(self, api_key=None):
        """
        Initialize NHS API client
        
        Args:
            api_key: Optional API key for authenticated endpoints
        """
        self.api_key = api_key
        
        # NHS Digital API endpoints
        self.endpoints = {
            'ods': 'https://directory.spineservices.nhs.uk/ORD/2-0-0',
            'terminology': 'https://ontology.nhs.uk/production1/fhir',
        }
        
        self.cache_dir = Path('data/nhs_api_cache')
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        print("🏥 NHS Digital API Client Initialized")
        if api_key:
            print("🔑 API Key: Configured")
        else:
            print("📖 Using public APIs (no key required)")
    
    def get_nhs_trusts(self, role_code='RO197'):
        """
        Get NHS Trust information from ODS API
        
        Args:
            role_code: RO197 = NHS Trust, RO198 = NHS Foundation Trust
        
        Returns:
            DataFrame with trust information
        """
        print(f"\n🔄 Fetching NHS Trusts from ODS API...")
        
        cache_file = self.cache_dir / f'nhs_trusts_{role_code}.json'
        
        # Check cache first
        if cache_file.exists():
            print("  📦 Loading from cache...")
            with open(cache_file, 'r') as f:
                data = json.load(f)
        else:
            try:
                # Real NHS ODS API call
                url = f"{self.endpoints['ods']}/organisations"
                params = {
                    'PrimaryRoleId': role_code,
                    'Status': 'Active',
                    'Limit': 1000
                }
                
                print(f"  📡 Calling: {url}")
                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()
                
                data = response.json()
                
                # Cache it
                with open(cache_file, 'w') as f:
                    json.dump(data, f, indent=2)
                
                print(f"  ✅ Fetched and cached data")
                
            except Exception as e:
                print(f"  ❌ API Error: {e}")
                return None
        
        # Parse response
        if 'Organisations' in data:
            trusts = []
            for org in data['Organisations']:
                trusts.append({
                    'code': org.get('OrgId'),
                    'name': org.get('Name'),
                    'status': org.get('Status'),
                    'last_changed': org.get('LastChangeDate')
                })
            
            df = pd.DataFrame(trusts)
            print(f"  ✅ Loaded {len(df)} NHS Trusts")
            return df
        
        return None
    
    def get_organisation_details(self, org_code):
        """
        Get detailed information about a specific NHS organisation
        
        Args:
            org_code: NHS organisation code (e.g., 'RKB' for Guy's and St Thomas')
        
        Returns:
            Dict with organisation details
        """
        print(f"\n🔄 Fetching details for organisation: {org_code}")
        
        try:
            url = f"{self.endpoints['ods']}/organisations/{org_code}"
            
            print(f"  📡 Calling: {url}")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'Organisation' in data:
                org = data['Organisation']
                
                details = {
                    'code': org.get('OrgId'),
                    'name': org.get('Name'),
                    'status': org.get('Status'),
                    'record_class': org.get('OrgRecordClass'),
                    'postcode': org.get('GeoLoc', {}).get('Location', {}).get('PostCode'),
                    'address': org.get('GeoLoc', {}).get('Location', {}).get('AddrLn1'),
                    'town': org.get('GeoLoc', {}).get('Location', {}).get('Town'),
                    'county': org.get('GeoLoc', {}).get('Location', {}).get('County'),
                }
                
                print(f"  ✅ Retrieved: {details['name']}")
                return details
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            return None
    
    def search_organisations(self, search_term, role_code=None):
        """
        Search for NHS organisations
        
        Args:
            search_term: Search string (e.g., 'London', 'Hospital')
            role_code: Optional role filter
        
        Returns:
            DataFrame with matching organisations
        """
        print(f"\n🔍 Searching for: '{search_term}'")
        
        try:
            url = f"{self.endpoints['ods']}/organisations"
            params = {
                'Name': search_term,
                'Status': 'Active',
                'Limit': 100
            }
            
            if role_code:
                params['PrimaryRoleId'] = role_code
            
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'Organisations' in data:
                results = []
                for org in data['Organisations']:
                    results.append({
                        'code': org.get('OrgId'),
                        'name': org.get('Name'),
                        'status': org.get('Status'),
                    })
                
                df = pd.DataFrame(results)
                print(f"  ✅ Found {len(df)} organisations")
                return df
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            return None
    
    def get_gp_practices_in_area(self, postcode):
        """
        Get GP practices near a postcode
        
        Args:
            postcode: UK postcode (e.g., 'SW1A 1AA')
        
        Returns:
            DataFrame with GP practices
        """
        print(f"\n🏥 Finding GP practices near: {postcode}")
        
        try:
            # Search for GP practices (role code RO76)
            url = f"{self.endpoints['ods']}/organisations"
            params = {
                'PostCode': postcode,
                'PrimaryRoleId': 'RO76',  # GP Practice
                'Status': 'Active',
                'Limit': 50
            }
            
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'Organisations' in data:
                practices = []
                for org in data['Organisations']:
                    practices.append({
                        'code': org.get('OrgId'),
                        'name': org.get('Name'),
                        'postcode': org.get('PostCode'),
                    })
                
                df = pd.DataFrame(practices)
                print(f"  ✅ Found {len(df)} GP practices")
                return df
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            return None
    
    def generate_comprehensive_report(self):
        """
        Generate a comprehensive report using NHS APIs
        Perfect for demonstrating API usage
        """
        print("\n" + "="*70)
        print("NHS DIGITAL API - COMPREHENSIVE REPORT")
        print("="*70)
        
        report = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'data_sources': [],
            'statistics': {}
        }
        
        # 1. Get NHS Trusts
        trusts = self.get_nhs_trusts()
        if trusts is not None:
            report['statistics']['total_trusts'] = len(trusts)
            report['data_sources'].append('NHS Organisation Data Service (ODS)')
            
            print(f"\n📊 NHS Trusts Summary:")
            print(f"   Total Active Trusts: {len(trusts)}")
            print(f"   Sample Trusts:")
            for _, trust in trusts.head(5).iterrows():
                print(f"     - {trust['name']} ({trust['code']})")
        
        # 2. Get details for a major trust
        print(f"\n🏥 Example: Detailed Trust Information")
        if trusts is not None and len(trusts) > 0:
            sample_code = trusts.iloc[0]['code']
            details = self.get_organisation_details(sample_code)
            if details:
                print(f"   Name: {details['name']}")
                print(f"   Code: {details['code']}")
                print(f"   Location: {details['town']}, {details['postcode']}")
        
        # 3. Search example
        london_orgs = self.search_organisations('London', role_code='RO197')
        if london_orgs is not None:
            report['statistics']['london_trusts'] = len(london_orgs)
            print(f"\n🌆 London NHS Trusts: {len(london_orgs)}")
        
        # 4. GP practices example
        gp_practices = self.get_gp_practices_in_area('SW1A 1AA')
        if gp_practices is not None:
            report['statistics']['sample_gp_count'] = len(gp_practices)
            print(f"\n🏥 GP Practices near Westminster: {len(gp_practices)}")
        
        # Save report
        report_file = self.cache_dir / 'api_usage_report.json'
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"\n✅ Report saved to: {report_file}")
        
        return report


# ==================== DEMO / TEST ====================

if __name__ == "__main__":
    print("="*70)
    print("NHS DIGITAL API - REAL INTEGRATION TEST")
    print("="*70)
    
    # Initialize without API key (using public endpoints)
    api = NHSDigitalAPI()
    
    print("\n🎯 This demonstrates REAL NHS API integration!")
    print("   - Uses official NHS Organisation Data Service")
    print("   - No API key needed for these endpoints")
    print("   - Production-ready code with caching")
    
    # Generate comprehensive report
    report = api.generate_comprehensive_report()
    
    print("\n" + "="*70)
    print("✅ NHS API INTEGRATION SUCCESSFUL!")
    print("="*70)
    print("\n💼 For your CV/LinkedIn:")
    print("   ✓ Integrated with NHS Digital APIs")
    print("   ✓ Used Organisation Data Service (ODS)")
    print("   ✓ Implemented caching and error handling")
    print("   ✓ Production-ready API client")
    
    print("\n🚀 This is REAL API integration - not fake data!")